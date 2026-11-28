"""Run the disk-backed global-pair Schwarz solver on a configurable synthetic volume.

Example for an allocated CUDA GPU with at least 32 GiB, from the repository root:

    python benchmarks/winding/schwarz_throughput.py --device cuda:0 --dtype float32 --kernel eager \
      --shape 256 256 256 --chunk 128 --halo 8 --coarse-factor 16 --pairs 150000 \
      --pair-span 12 --sweeps 3 --maxiter 1500 --rtol 1e-5 --gpu-budget-mib 32768 \
      --store-budget-mib 4096 --warmups 1 --repeats 3 --output schwarz-throughput.json

Each repeat starts a fresh checkpoint and fresh constraint caches. Elapsed time includes
pair construction, observation generation, coarse and local solves and checkpoint I/O.
The post-run check reads decoded cores; no dense operator or full-volume field is created.
Use --kernel fused to benchmark the CUDA/Triton backend. Its first compilation runs in warmup.
Cross-block pair counts compare the owned cores of the two floor-rounded endpoint voxels;
the interpolation stencil at either endpoint can touch additional cores.
"""

import argparse
import hashlib
import itertools
import json
import math
import statistics
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from schwarz_precision import check_kernel, git_head, hardware

import block_solver
from constraint_templates import StencilConstraints
from field_store import BlockStore

MIB = 1024**2
WAVES = ((0.25, 13), (0.1875, 11), (0.125, 9))


def field(x, y, z):
    value = x / 32 + y / 64 - z / 128 + x * y / 32768 - y * z / 65536
    # At fibre endpoints evaluate the trilinear interpolant of the sampled waves.
    for position, (amplitude, period) in zip((x, y, z), WAVES, strict=True):
        left = np.floor(position)
        fraction = position - left
        k = 2 * np.pi / period
        value = value + amplitude * ((1 - fraction) * np.sin(k * left) + fraction * np.sin(k * (left + 1)))
    return value


def xyz_grid(lo, hi):
    z, y, x = (np.arange(start, stop, dtype=np.float64) for start, stop in zip(lo, hi, strict=True))
    return x[None, None, :], y[None, :, None], z[:, None, None]


def observations(receipt, shape):
    def load(lo, hi):
        x, y, z = xyz_grid(lo, hi)
        target = np.empty((*tuple(np.subtract(hi, lo)), 3), dtype=np.float32)
        target[..., 0] = 1 / 32 + y / 32768
        target[..., 1] = 1 / 64 + x / 32768 - z / 65536
        target[..., 2] = -1 / 128 - y / 65536
        for axis, (position, (amplitude, period)) in enumerate(zip((x, y, z), WAVES, strict=True)):
            # The average of adjacent derivative samples equals the discrete wave increment.
            k = 2 * np.pi / period
            target[..., axis] += 2 * amplitude * np.tan(k / 2) * np.cos(k * position)
        weights = np.asarray(0.75 + (x + 2 * y + z) / sum(shape), dtype=np.float32)
        return target, weights, np.ones(weights.shape, dtype=bool), receipt

    return load


def make_pairs(args):
    if args.pairs == 0:
        return None, 0
    rng = np.random.default_rng(args.seed)
    last = (np.asarray(args.shape[::-1]) - 1) * 8
    start = rng.integers(0, last + 1, size=(args.pairs, 3))
    span = 8 * args.pair_span
    end = np.clip(start + rng.integers(-span, span + 1, size=start.shape), 0, last)
    start, end = start / 8, end / 8
    crosses = int(np.any(start // args.chunk != end // args.chunk, axis=1).sum())
    pairs = StencilConstraints.pairs(
        start,
        end,
        (0, 0, 0),
        (1, 1, 1),
        args.shape,
        weight=args.pair_weight,
        targets=field(*start.T) - field(*end.T),
        cache_bytes=args.pair_cache_mib * MIB,
        spatial_index_bytes=args.pair_index_mib * MIB,
    )
    return pairs, crosses


def checkpoint_diagnostics(root, order, shape, chunk):
    checkpoint = json.loads((root / "CHECKPOINT.json").read_text())
    maximum = squared = 0.0
    with BlockStore(root, shape, chunk, checkpoint["identity"], resume=True) as store:
        for key in order:
            lo = np.asarray(key) * chunk
            hi = np.minimum(lo + chunk, shape)
            difference = store.read(lo, hi) - field(*xyz_grid(lo, hi))
            if not np.isfinite(difference).all():
                raise RuntimeError(f"nonfinite decoded field in core {key}")
            maximum = max(maximum, float(np.max(np.abs(difference))))
            squared += float(np.sum(difference**2))
    local = checkpoint["progress"]["solver"]
    return {
        "decoded": {"max_abs_turns": maximum, "rms_turns": math.sqrt(squared / math.prod(shape))},
        "last_local_iterations": local["iterations"],
        "last_local_relative_residual": local["relative_residual"],
        "last_local_kernel": local.get("kernel", "eager"),
    }


def run_once(args, device, root, order, identity, receipt):
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    pairs, crossing = make_pairs(args)
    solve_started = time.perf_counter()
    result = block_solver.solve_blocks(
        root,
        args.shape,
        args.chunk,
        identity,
        observations(receipt, args.shape),
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        order=order,
        constraints=pairs,
        halo=args.halo,
        sweeps=args.sweeps,
        rtol=args.rtol,
        maxiter=args.maxiter,
        dtype=args.dtype,
        kernel=args.kernel,
        device=str(device),
        coarse_factor=args.coarse_factor,
        coarse_workers=1,
        max_bytes=args.store_budget_mib * MIB,
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    ended = time.perf_counter()
    if result["status"] != "SWEEP_BUDGET_REACHED" or len(result["completed_sweeps"]) != args.sweeps:
        raise RuntimeError(f"incomplete Schwarz run: {result['status']}")
    if not result["local_solves_converged"]:
        raise RuntimeError("local solver exhausted its iteration budget")
    total = ended - started
    nodes = math.prod(args.shape)
    return dict(
        elapsed_seconds=total,
        pair_setup_seconds=solve_started - started,
        solve_seconds=ended - solve_started,
        volume_nodes_per_second=nodes / total,
        owned_node_visits_per_second=nodes * args.sweeps / total,
        cross_block_pairs=crossing,
        local_solves=len(order) * args.sweeps,
        peak_allocated_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        peak_reserved_cuda_bytes=torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        checkpoint_file_bytes=sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
        **checkpoint_diagnostics(root, order, args.shape, args.chunk),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="cpu or cuda[:index]")
    parser.add_argument("--dtype", choices=("float32", "float64"), default="float32")
    parser.add_argument("--kernel", choices=("eager", "fused"), default="eager", help="fused requires CUDA and Triton")
    parser.add_argument("--shape", type=int, nargs=3, metavar=("Z", "Y", "X"), default=(16, 16, 32))
    parser.add_argument("--chunk", type=int, default=16)
    parser.add_argument("--halo", type=int, default=2)
    parser.add_argument("--coarse-factor", type=int, default=4)
    parser.add_argument("--pairs", type=int, default=100)
    parser.add_argument("--pair-span", type=int, default=4, help="maximum pair displacement per axis in grid steps")
    parser.add_argument("--pair-weight", type=float, default=1.0)
    parser.add_argument("--pair-cache-mib", type=int, default=64)
    parser.add_argument("--pair-index-mib", type=int, default=64)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--sweeps", type=int, default=2)
    parser.add_argument("--maxiter", type=int, default=1500)
    parser.add_argument("--rtol", type=float, default=1e-5)
    parser.add_argument("--store-budget-mib", type=int, default=1024, help="BlockStore checkpoint budget per run")
    parser.add_argument("--gpu-budget-mib", type=int, help="cap the selected PyTorch CUDA caching allocator")
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--work-dir", type=Path, help="existing directory for temporary checkpoints")
    parser.add_argument("--output", type=Path, help="also write JSON results to a new file")
    args = parser.parse_args()
    if (
        min(args.shape) < 2
        or min(
            args.chunk,
            args.sweeps,
            args.repeats,
            args.warmups,
            args.threads,
            args.maxiter,
            args.store_budget_mib,
            args.pair_span,
        )
        < 1
    ):
        parser.error("invalid grid, iteration or benchmark budget")
    if args.coarse_factor < 2 or min(args.halo, args.pairs, args.pair_cache_mib, args.pair_index_mib, args.seed) < 0:
        parser.error("invalid geometry, pair count, cache budget or seed")
    if not (0 < args.rtol < 1 and 0 < args.pair_weight < math.inf):
        parser.error("invalid local tolerance or constraint weight")
    if args.output and args.output.exists():
        parser.error("output file already exists")
    device = torch.device(args.device)
    if device.type not in {"cpu", "cuda"} or (device.type == "cpu" and device.index is not None):
        parser.error("choose cpu or cuda[:index]")
    if device.type == "cuda":
        if not torch.cuda.is_available() or (device.index or 0) >= torch.cuda.device_count():
            parser.error(f"CUDA device unavailable: {device}")
        torch.cuda.set_device(device.index if device.index is not None else torch.cuda.current_device())
    if args.gpu_budget_mib is not None:
        if device.type != "cuda":
            parser.error("--gpu-budget-mib requires CUDA")
        total_vram = torch.cuda.get_device_properties(device).total_memory
        if not 0 < args.gpu_budget_mib * MIB <= total_vram:
            parser.error("CUDA allocator budget must be positive and fit the physical GPU")
        torch.cuda.set_per_process_memory_fraction(args.gpu_budget_mib * MIB / total_vram, device)
    check_kernel(parser, args.kernel, device)
    torch.set_num_threads(args.threads)
    order = list(itertools.product(*(range(math.ceil(n / args.chunk)) for n in args.shape)))
    if len(order) < 2:
        parser.error("choose at least two owned blocks for Schwarz")
    identity = dict(
        case="multilinear-plus-waves-v1",
        shape=args.shape,
        seed=args.seed,
        pairs=args.pairs,
        pair_span=args.pair_span,
        pair_weight=args.pair_weight,
    )
    receipt = {"synthetic": hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()}
    trials = []
    for repeat in range(args.warmups + args.repeats):
        with tempfile.TemporaryDirectory(prefix="schwarz-throughput-", dir=args.work_dir) as parent:
            trial = run_once(args, device, Path(parent) / "checkpoint", order, identity, receipt)
        if args.kernel == "fused" and not trial["last_local_kernel"].startswith("fused"):
            raise RuntimeError("requested fused kernel fell back during solve")
        if repeat >= args.warmups:
            trials.append(trial)
    median = statistics.median(trial["elapsed_seconds"] for trial in trials)
    nodes = math.prod(args.shape)
    report = dict(
        hardware=hardware(device),
        git_head=git_head(),
        fixture=identity["case"],
        config={k: v for k, v in vars(args).items() if k not in {"output", "work_dir"}},
        blocks=len(order),
        volume_nodes=nodes,
        median_seconds=median,
        volume_nodes_per_second=nodes / median,
        owned_node_visits_per_second=nodes * args.sweeps / median,
        trials=trials,
    )
    output = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        with args.output.open("x") as f:
            print(output, file=f)
    print(output)


if __name__ == "__main__":
    main()
