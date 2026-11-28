"""Check the two-level global-pair Schwarz runner against an independent dense FP64 solve.

Run from the repository with python benchmarks/winding/schwarz_precision.py --device cpu
or --device cuda:0. Timings cover a fresh end-to-end solve, including checkpoint I/O.
"""

import argparse
import hashlib
import json
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import scipy
import torch

SOURCE = Path(__file__).resolve().parents[2] / "src"
sys.path.insert(0, str(SOURCE))

import block_solver  # noqa: E402
import field_kernels  # noqa: E402
from constraint_templates import StencilConstraints  # noqa: E402
from field_store import BlockStore  # noqa: E402

SHAPE = (4, 4, 8)
CHUNK = 4
ORDER = ((0, 0, 0), (0, 0, 1))
SPACING = np.array([1.5, 0.75, 2.0])
ORIGIN = np.array([4.0, -2.0, 8.0])
# Fractional XYZ grid coordinates. Two pairs cross the partition at x=4.
A = np.array([[1.25, 0.5, 1.5], [6.5, 1.75, 0.25], [0.25, 2.25, 0.75]])
B = np.array([[5.75, 2.25, 0.5], [2.75, 0.25, 2.25], [2.25, 1.25, 1.5]])
PAIR_WEIGHT = np.array([1.5, 2.0, 0.625])
PAIR_TARGET = np.array([-0.25, 0.5, 0.125])

# Absolute field error is in turns. The free residual uses the norm of the anchored RHS.
LIMITS = {
    "float32": {"local_rtol": 1e-6, "field_max_abs": 2e-5, "free_relative_residual": 2e-5},
    "float64": {"local_rtol": 1e-10, "field_max_abs": 2e-6, "free_relative_residual": 2e-6},
}
STORAGE_ATOL = 1e-7  # absolute turns, scoped to this O(1)-amplitude fixture


def fixture():
    z, y, x = np.indices(SHAPE)
    gradients = np.stack((0.125 + 0.01 * y, -0.09 + 0.02 * z, 0.0625 - 0.006 * x), axis=-1).astype(np.float32)
    weights = (0.7 + 0.05 * (2 * z + y + x)).astype(np.float32)
    anchors = np.full(SHAPE, np.nan)
    anchors[0, 0, 0], anchors[-1, -1, -1] = 0.375, -0.25
    return gradients, weights, anchors


def interpolation_row(xyz):
    """Evaluate eight trilinear basis functions as a dense row in ZYX storage order."""
    position = xyz[::-1]
    base = np.floor(position).astype(int)
    fraction = position - base
    row = np.zeros(SHAPE)
    for offset in np.ndindex(2, 2, 2):
        row[tuple(base + offset)] = np.prod(np.where(offset, fraction, 1.0 - fraction))
    return row.ravel()


def dense_reference(gradients, weights, anchors):
    """Assemble weighted edge and pair equations directly; eliminate prescribed nodes."""
    grad64, weights64 = gradients.astype(np.float64), weights.astype(np.float64)
    rows, precision, targets = [], [], []
    for point in np.ndindex(SHAPE):
        for axis in range(3):
            if point[axis] + 1 == SHAPE[axis]:
                continue
            neighbor = list(point)
            neighbor[axis] += 1
            neighbor = tuple(neighbor)
            equation = np.zeros(SHAPE)
            equation[point], equation[neighbor] = -1.0, 1.0
            rows.append(equation.ravel())
            precision.append(0.5 * (weights64[point] + weights64[neighbor]))
            component = 2 - axis
            targets.append(0.5 * (grad64[point][component] + grad64[neighbor][component]) * SPACING[component])
    for start, end, weight, target in zip(A, B, PAIR_WEIGHT, PAIR_TARGET, strict=True):
        rows.append(interpolation_row(start) - interpolation_row(end))
        precision.append(weight)
        targets.append(target)
    design = np.stack(rows)
    # Solve the square-root weighted rectangular system via SVD, independently of the core's PCG.
    design *= np.sqrt(precision)[:, None]
    response = np.sqrt(precision) * targets
    truth = anchors.ravel().copy()
    free = np.isnan(truth)
    rhs = response - design[:, ~free] @ truth[~free]
    truth[free], _, rank, _ = np.linalg.lstsq(design[:, free], rhs, rcond=None)
    if rank != free.sum():
        raise RuntimeError("dense fixture has a singular anchored design")
    return truth.reshape(SHAPE), design, response, free, np.linalg.norm(design[:, free].T @ rhs)


def errors(field, reference):
    truth, design, response, free, rhs_norm = reference
    residual = design[:, free].T @ (design @ field.ravel() - response)
    return {
        "field_max_abs": float(np.max(np.abs(field - truth))),
        "free_relative_residual": float(np.linalg.norm(residual) / rhs_norm),
        "anchor_max_abs": float(np.max(np.abs((field - truth).ravel()[~free]))),
    }


def solve_once(root, device, dtype, sweeps, data, capture, kernel):
    gradients, weights, anchors = data
    support = np.ones(SHAPE, dtype=bool)
    receipt = {"fixture": hashlib.sha256(gradients.tobytes() + weights.tobytes() + anchors.tobytes()).hexdigest()}

    def slices(lo, hi):
        return tuple(slice(start, stop) for start, stop in zip(lo, hi, strict=True))

    def load(lo, hi):
        box = slices(lo, hi)
        return gradients[box], weights[box], support[box], receipt

    options = dict(
        shape=SHAPE,
        chunk=CHUNK,
        identity={"case": "precision-v1", **receipt},
        load_observations=load,
        origin_xyz=ORIGIN,
        spacing_xyz=SPACING,
        order=ORDER,
        fixed=lambda lo, hi: anchors[slices(lo, hi)],
        constraints=StencilConstraints.pairs(
            ORIGIN + SPACING * A,
            ORIGIN + SPACING * B,
            ORIGIN,
            SPACING,
            SHAPE,
            weight=PAIR_WEIGHT,
            targets=PAIR_TARGET,
        ),
        halo=2,
        sweeps=sweeps,
        rtol=LIMITS[dtype]["local_rtol"],
        maxiter=1000,
        dtype=dtype,
        device=str(device),
        kernel=kernel,
        coarse_factor=2,
        coarse_workers=1,
    )

    before = np.full(SHAPE, np.nan) if capture else None

    class CapturingStore(BlockStore):
        def commit(self, key, values, progress, *args, **kwargs):
            if progress["sweep"] == sweeps:
                lo = np.asarray(key) * CHUNK
                before[slices(lo, lo + values.shape)] = values
            return super().commit(key, values, progress, *args, **kwargs)

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    if capture:
        with patch.object(block_solver, "BlockStore", CapturingStore):
            result = block_solver.solve_blocks(root, **options)
    else:
        result = block_solver.solve_blocks(root, **options)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    if result["status"] != "SWEEP_BUDGET_REACHED" or len(result["completed_sweeps"]) != sweeps:
        raise RuntimeError(f"incomplete Schwarz run: {result['status']}")
    manifest = json.loads((root / "CHECKPOINT.json").read_text())
    if kernel == "fused" and not manifest["progress"]["solver"].get("kernel", "eager").startswith("fused"):
        raise RuntimeError("requested fused kernel fell back during solve")
    with BlockStore(root, SHAPE, CHUNK, manifest["identity"], resume=True) as store:
        decoded = store.read((0, 0, 0), SHAPE)
    if before is not None and not np.isfinite(before).all():
        raise RuntimeError("final pre-encoding capture incomplete")
    return decoded, before, elapsed


def run_case(device, dtype, sweeps, warmups, repeats, data, reference, kernel):
    times, timed_errors = [], []
    diagnostic = {}
    for i in range(warmups + repeats):
        with tempfile.TemporaryDirectory(prefix="schwarz-precision-") as directory:
            decoded, before, elapsed = solve_once(
                Path(directory) / "checkpoint", device, dtype, sweeps, data, capture=i == 0, kernel=kernel
            )
        if before is not None:
            diagnostic = {
                "pre_encoding": errors(before, reference),
                "decoded": errors(decoded, reference),
                "storage_max_abs": float(np.max(np.abs(before - decoded))),
            }
        if i >= warmups:
            times.append(elapsed)
            timed_errors.append(errors(decoded, reference))
    measurements = [diagnostic["pre_encoding"], diagnostic["decoded"], *timed_errors]
    limits = LIMITS[dtype]
    passed = (
        all(
            m["field_max_abs"] <= limits["field_max_abs"]
            and m["free_relative_residual"] <= limits["free_relative_residual"]
            and m["anchor_max_abs"] <= STORAGE_ATOL
            for m in measurements
        )
        and diagnostic["storage_max_abs"] <= STORAGE_ATOL
    )
    return dict(
        dtype=dtype,
        limits={**limits, "anchor_and_storage_max_abs": STORAGE_ATOL},
        **diagnostic,
        timed_decoded=timed_errors,
        elapsed_seconds=times,
        median_seconds=statistics.median(times),
        passed=passed,
    )


def hardware(device):
    model = platform.processor() or platform.machine()
    if platform.system() == "Darwin":
        info = subprocess.run(["system_profiler", "-json", "SPHardwareDataType"], capture_output=True, text=True)
        if info.returncode == 0:
            model = json.loads(info.stdout)["SPHardwareDataType"][0].get("chip_type", model)
    elif Path("/proc/cpuinfo").is_file():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                model = line.partition(":")[2].strip()
                break
    result = dict(
        device=str(device),
        os=platform.platform(),
        cpu=model,
        machine=platform.machine(),
        python=platform.python_version(),
        torch=str(torch.__version__),
        numpy=np.__version__,
        scipy=scipy.__version__,
        torch_threads=torch.get_num_threads(),
        torch_cuda=torch.version.cuda,
    )
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result["gpu"] = dict(
            name=props.name,
            capability=[props.major, props.minor],
            multiprocessors=props.multi_processor_count,
            memory_bytes=props.total_memory,
        )
    return result


def git_head():
    if not shutil.which("git"):
        return None
    revision = subprocess.run(["git", "-C", str(SOURCE), "rev-parse", "HEAD"], capture_output=True, text=True)
    return revision.stdout.strip() if revision.returncode == 0 else None


def check_kernel(parser, kernel, device):
    if kernel == "fused":
        reason = field_kernels.unavailable_reason(device, "jacobi", False)
        if reason is not None:
            parser.error(f"requested fused kernel unavailable: {reason}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    parser.add_argument("--kernel", choices=("eager", "fused"), default="eager", help="fused requires CUDA and Triton")
    parser.add_argument("--sweeps", type=int, default=5)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1, help="PyTorch intra-op threads")
    parser.add_argument("--output", type=Path, help="also write JSON results to a new file")
    args = parser.parse_args()
    if min(args.sweeps, args.warmups, args.repeats, args.threads) < 1:
        parser.error("sweeps, warmups, repeats and threads must be positive")
    if args.output and args.output.exists():
        parser.error("output file already exists")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and device.index is not None):
        parser.error("choose cpu or cuda[:index]")
    if device.type == "cuda" and (not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count()):
        parser.error(f"CUDA device unavailable: {device}")
    check_kernel(parser, args.kernel, device)
    torch.set_num_threads(args.threads)
    data = fixture()
    reference = dense_reference(*data)
    report = dict(
        hardware=hardware(device),
        git_head=git_head(),
        kernel=args.kernel,
        observation_dtype=str(data[0].dtype),
        reference="NumPy FP64 weighted least squares (SVD), two fixed nodes eliminated",
        fibre_pairs=len(A),
        shape_zyx=SHAPE,
        chunk=CHUNK,
        halo=2,
        coarse_factor=2,
        sweeps=args.sweeps,
        warmups=args.warmups,
        repeats=args.repeats,
        cases=[
            run_case(device, dtype, args.sweeps, args.warmups, args.repeats, data, reference, args.kernel)
            for dtype in LIMITS
        ],
    )
    report["passed"] = all(case["passed"] for case in report["cases"])
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as file:
            print(output, file=file)
    print(output)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
