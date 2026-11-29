"""Public construction routes bind an optional algebraic field budget to calibrated turns."""

import json
from fractions import Fraction
from pathlib import Path

import numpy as np
import pytest
from test_dataset_runner import arrival_dataset, dataset_files

from dataset_config import field_accuracy_options, field_bound_turns, load_dataset, record_field_accuracy


def configured(tmp_path, atol):
    path = dataset_files(tmp_path / "inputs")
    raw = json.loads(path.read_text())
    raw["solver"]["field_atol_turns"] = atol
    path.write_text(json.dumps(raw))
    return path


@pytest.mark.parametrize("atol", [0, -1, True])
def test_dataset_rejects_invalid_field_budget(tmp_path, atol):
    with pytest.raises(ValueError, match="field_atol_turns"):
        load_dataset(configured(tmp_path, atol))


def test_unrepresentable_raw_field_budget_fails():
    with pytest.raises(ValueError, match="raw field units"):
        field_accuracy_options({"field_atol_turns": 1e-300}, 1e-300)


def test_turns_conversion_rounds_in_the_certifying_direction():
    raw = field_accuracy_options({"field_atol_turns": 0.1}, 1.5)["field_atol"]
    assert Fraction(raw) <= Fraction(0.1) * Fraction(1.5)
    turns = field_bound_turns(1.0, 3.0)
    assert Fraction(turns) * 3 >= 1
    assert field_bound_turns(0.25, 0.5) == 0.5
    with pytest.raises(ValueError, match="exactly representable"):
        field_accuracy_options({"field_atol_turns": 0.1}, 2**53 + 1)


@pytest.mark.parametrize(
    "report",
    [
        {"field_atol": 0.25},
        {"field_atol": 0.25, "field_error_bound": 1.0},
        {"field_atol": 0.5, "field_error_bound": 0.0},
    ],
)
def test_converged_route_requires_field_bound_for_declared_tolerance(report):
    with pytest.raises(ValueError, match="requested finite field error bound"):
        record_field_accuracy({"converged": True, **report}, {"field_atol_turns": 0.5}, 0.5)


def test_global_field_budget_and_unrelated_solver_modes(tmp_path):
    from run_coherence import arrival_boundary_run, global_run

    from paris_solve import main as legacy_main

    path = configured(tmp_path, 0.1)
    dataset = load_dataset(path)
    built = global_run(dataset, tmp_path / "global", "cpu")
    case = built["cases"]["B2"]
    assert case["converged"] and case["field_atol"] == pytest.approx(0.15)
    assert case["field_error_bound_turns"] == pytest.approx(case["field_error_bound"] / dataset["sheet_step"])
    assert case["field_error_bound_turns"] <= 0.1
    with pytest.raises(ValueError, match="field_atol_turns.*arrival"):
        arrival_boundary_run(dataset, tmp_path / "arrival")
    with pytest.raises(ValueError, match="field_atol_turns.*legacy"):
        legacy_main(["--config", str(path), "--output", str(tmp_path / "legacy.npy"), "--prediction-only"])


@pytest.mark.parametrize("budget", [0.1, 1e-30])
def test_sealed_legacy_seed_and_certified_candidate(tmp_path, budget):
    from sealed_predict import build_parser, predict

    path = configured(tmp_path, budget)
    dataset = load_dataset(path)
    grid = dataset["grid"]
    hi = np.asarray(grid["origin_xyz"]) + np.asarray(grid["spacing_xyz"]) * np.asarray(grid["shape_zyx"])[::-1]
    manifest, development = tmp_path / "geometry.json", tmp_path / "development.json"
    groups = [dict(group_id="group", collection_ids=[], grid={**grid, "hi_xyz": hi.tolist()})]
    manifest.write_text(
        json.dumps(
            dict(
                frame=dataset["frame"],
                initial_test={"groups": groups},
                label_files={"initial-test-labels.json": {"sha256": "a" * 64}},
            )
        )
    )
    development.write_text(
        json.dumps({"rows": [dict(collection_id="controlled", covered=True, dw=1, phi_a=0, phi_b=1.5)]})
    )
    out = tmp_path / "predictions"
    args = build_parser().parse_args(
        [
            "predict",
            "--config",
            str(path),
            "--manifest",
            str(manifest),
            "--development",
            str(development),
            "--output",
            str(out),
        ]
    )
    if budget == 1e-30:
        with pytest.raises(ValueError, match="unconverged"):
            predict(args)
        assert not (out / "PREDICTIONS_SEALED.json").exists()
        assert not (out / "group0_candidate.npy").exists()
        return
    predict(args)
    artifact = json.loads((out / "PREDICTIONS_SEALED.json").read_text())["artifacts"][0]
    initial = json.loads(Path(artifact["baseline"] + ".json").read_text())
    candidate = json.loads(Path(artifact["candidate"] + ".json").read_text())
    assert "legacy initializer" in initial["config"]["field_accuracy_scope"]
    assert "field_error_bound" not in initial["solver"]
    assert candidate["solver"]["field_error_bound_turns"] <= 0.1
    assert candidate["solver"]["field_atol"] == pytest.approx(0.15)


def test_local_and_continuous_pilot_scope(tmp_path):
    from run_coherence import continuous_pilot_run, local_run

    path = arrival_dataset(tmp_path / "inputs")
    config = json.loads(path.read_text())
    config["solver"]["field_atol_turns"] = 1.0
    config["context"].update(halo=1, sweeps=1)
    path.write_text(json.dumps(config))
    dataset = load_dataset(path)
    cases = local_run(dataset, tmp_path / "local", "cpu")["cases"]
    assert cases["B2"]["field_atol"] == 1.5 and cases["B2"]["field_error_bound_turns"] <= 1.0
    assert cases["B5"]["convergence_criterion"] == "arrival_residual"
    assert "field_atol" not in cases["B5"]
    pilot_output = tmp_path / "continuous"
    continuous_pilot_run(dataset, pilot_output, "cpu")
    receipt = json.loads((pilot_output / "pilot/receipt.json").read_text())
    assert receipt["configuration"]["field_atol_turns"] == 1.0 and receipt["global_converged"]
    final = json.loads((pilot_output / "pilot/assembled.npy.json").read_text())["solver"]
    assert final["field_atol"] == 1.5 and final["field_error_bound_turns"] <= 1.0


@pytest.mark.parametrize("route", ["continuous-pilot", "coarse"])
@pytest.mark.parametrize(
    "rtol,budget,noise,comparison,residual,global_ok",
    [
        (0.1, 1.0, 0, True, True, True),
        (0.1, 1e-30, 0, True, True, False),
        (1e-5, None, 0.01, True, False, False),
        (0.1, None, 1, False, True, True),
    ],
)
def test_pilot_exit_requires_comparisons_and_assembled_field(
    tmp_path, monkeypatch, route, rtol, budget, noise, comparison, residual, global_ok
):
    import sys

    import run_coherence

    import coarse_reference

    path = arrival_dataset(tmp_path / "inputs")
    config = json.loads(path.read_text())
    config["solver"]["rtol"] = rtol
    config["context"].update(sweeps=1, halo=1)
    if budget is not None:
        config["solver"]["field_atol_turns"] = budget
    if noise:
        rng = np.random.default_rng(1)
        shape = tuple(config["grid"]["shape_zyx"])
        for axis in ("nx", "ny", "nz"):
            component = noise * rng.normal(size=shape)
            if noise < 1 and axis == "nx":
                component += 1
            np.save(path.parent / f"{axis}.npy", component.astype(np.float32))
    path.write_text(json.dumps(config))
    output = tmp_path / "run"
    args = ["--config", str(path), "--output", str(output), "--device", "cpu"]
    passed = comparison and global_ok
    if route == "continuous-pilot":
        monkeypatch.setattr(sys, "argv", ["run_coherence.py", route, *args])
        code = run_coherence.main()
        result = json.loads((output / "RESULTS.json").read_text())
        case = result["cases"]["continuous_pilot"]
        assert case["converged"] is passed
        assert case["global_residual_converged"] is residual and case["global_converged"] is global_ok
        assert case["comparison_passed"] is comparison
        assert ("assembled" in result["scores"]) is passed
        assert "monolithic" in result["scores"]
        output = output / "pilot"
    else:
        ref = path.parent / "reference.npy"
        code = coarse_reference.main([*args, "--reference-field", str(ref), "--reference-metadata", str(ref) + ".json"])
    receipt = json.loads((output / "receipt.json").read_text())
    assert receipt["global_residual_converged"] is residual and receipt["global_converged"] is global_ok
    assert receipt["comparison_passed"] is comparison
    assert code == (0 if passed else 2) and receipt["status"] == ("PASS" if passed else "FAIL")
    saved = json.loads((output / "assembled.npy.json").read_text())
    assert saved["solver"]["converged"] is global_ok and saved["pilot_gate_status"] == receipt["status"]
    sweep = json.loads((output / "assembled_sweep_1.npy.json").read_text())
    assert sweep["pilot_gate_status"] == saved["pilot_gate_status"]
    assert (output / "assembled.npy").is_file()


@pytest.mark.parametrize("budget,passed", [(100, True), (1e-8, False)])
def test_tile_gate_checks_decoded_whole_field(tmp_path, budget, passed):
    from coarse_reference import run_pilot_arrays

    shape = (5, 7, 9)
    target = 0.001 * np.random.default_rng(1).normal(size=(*shape, 3)).astype(np.float32)
    _, result, _, receipt = run_pilot_arrays(
        target,
        np.ones(shape),
        [1, 2, 3],
        halo=1,
        sweeps=1,
        rtol=0.5,
        sheet_step=2,
        field_atol_turns=budget,
        output=tmp_path,
    )
    assert result is not None and receipt["global_residual_converged"]
    assert receipt["global_converged"] is passed
    assert receipt["status"] == ("PASS" if passed else "FAIL")
    meta = json.loads((tmp_path / "assembled.npy.json").read_text())
    assert meta["solver"]["field_atol"] == 2 * budget
    assert meta["solver"]["field_error_bound_turns"] == pytest.approx(
        receipt["passes"][0]["global_field_error_bound_turns"]
    )
    assert meta["solver"]["field_accuracy_converged"] is passed
    assert meta["solver"]["field_residual_upper"] >= meta["solver"]["field_residual_norm"]
    if not passed:
        assert meta["field_status"] == "provisional_field_accuracy_above_tolerance"
    assert all("field_atol" not in s for s in receipt["solvers"].values())


@pytest.mark.parametrize("masked", [False, True])
@pytest.mark.parametrize("half_voxel", [False, True])
def test_tile_budget_checks_original_external_anchors(tmp_path, masked, half_voxel):
    from coarse_reference import run_pilot_arrays
    from paris_data import save_field
    from patch_check import sha256

    shape = (5, 5, 5)
    if half_voxel:
        # Both native float32 values are exact; their midpoint needs binary64.
        saved = np.full((5, 5, 6), 16_777_216, np.float32)
        saved[..., 1::2] = 16_777_218
    else:
        saved = np.full(shape, 16_777_217.0)
    reference = tmp_path / "reference.npy"
    reference_meta = dict(frame="tests", shape_zyx=list(saved.shape), origin_xyz=[0] * 3, spacing_xyz=[1] * 3)
    if masked:
        mask = tmp_path / "mask.npy"
        np.save(mask, np.ones(saved.shape, bool))
        reference_meta.update(support=mask.name, support_sha256=sha256(mask))
    save_field(reference, saved, reference_meta, {"converged": True, "dtype": saved.dtype.name})
    np.testing.assert_array_equal(np.load(reference), saved)
    output = tmp_path / "pilot"
    output.mkdir()
    _, result, _, receipt = run_pilot_arrays(
        np.zeros((*shape, 3)),
        np.ones(shape),
        [1] * 3,
        origin_xyz=[0.5 if half_voxel else 0, 0, 0],
        halo=1,
        sweeps=1,
        rtol=0.1,
        field_atol_turns=0.01,
        metadata={"frame": "tests"},
        external_reference=reference,
        external_metadata=reference.with_suffix(".npy.json"),
        output=output,
    )
    assert result is not None and receipt["status"] == "FAIL"
    assert not receipt["global_converged"]
    np.testing.assert_array_equal(np.load(output / "assembled.npy"), result)
    info = json.loads((output / "assembled.npy.json").read_text())["solver"]
    assert info["max_anchor_error"] == 1.0 and info["field_error_bound_turns"] is None


@pytest.mark.parametrize("operand", ["target", "weights"])
def test_tile_budget_checks_original_equations_before_float32_narrowing(tmp_path, operand):
    from coarse_reference import run_pilot_arrays
    from paris_data import save_field

    shape = (5, 5, 5)
    x = np.arange(shape[-1])
    target = np.zeros((*shape, 3))
    weights = np.ones(shape)
    if operand == "target":
        target[..., 0] = np.where(x % 2 == 0, 2**24, -(2**24))
        target[..., 1, 0] -= 1.0
        rounded = target.astype(np.float32)
        assert np.all(rounded[..., :-1, 0] + rounded[..., 1:, 0] == 0)
    else:
        target[..., 0] = 1
        weights.fill(2**24)
        weights[..., 1] += 1.0
        assert np.all(weights.astype(np.float32) == 2**24)
    reference = tmp_path / "zero.npy"
    ref_meta = dict(frame="tests", shape_zyx=list(shape), origin_xyz=[0] * 3, spacing_xyz=[1] * 3)
    save_field(reference, np.zeros(shape), ref_meta, {"converged": True})
    output = tmp_path / "pilot"
    output.mkdir()
    _, result, _, receipt = run_pilot_arrays(
        target,
        weights,
        [1] * 3,
        halo=1,
        sweeps=1,
        rtol=0.1,
        field_atol_turns=1e-10,
        metadata={"frame": "tests"},
        external_reference=reference,
        external_metadata=reference.with_suffix(".npy.json"),
        output=output,
    )
    assert result is not None and receipt["status"] == "FAIL" and not receipt["global_converged"]
    assert not np.any(result)
    info = json.loads((output / "assembled.npy.json").read_text())["solver"]
    assert info["field_residual_norm"] >= 0.5 and info["field_error_bound_turns"] > 1e-10


def test_local_budget_checks_float64_reference_faces(tmp_path):
    from run_coherence import local_run

    from paris_data import save_field
    from patch_check import sha256

    path = arrival_dataset(tmp_path / "inputs")
    config = json.loads(path.read_text())
    config["solver"]["field_atol_turns"] = 0.01
    grid = config["grid"]
    reference = path.parent / "float64-reference.npy"
    save_field(
        reference,
        np.full(grid["shape_zyx"], 16_777_217.0),
        dict(grid, voxel_um=config["voxel_um"], frame=config["frame"]),
        {"converged": True, "dtype": "float64"},
        config["sheet_step"],
    )
    config["artifacts"]["reference_field"] = {"path": reference.name, "sha256": sha256(reference)}
    path.write_text(json.dumps(config))
    output = tmp_path / "local"
    result = local_run(load_dataset(path), output, "cpu")
    info = result["cases"]["B2"]
    assert not info["converged"] and info["reason"] == "anchor_precision"
    assert info["max_anchor_error"] == 1.0 and not (output / "B2.npy").exists()


def test_certified_pilot_requires_exact_external_turn_unit(tmp_path):
    from coarse_reference import run_pilot_arrays
    from paris_data import save_field

    shape = (5, 5, 5)
    path = tmp_path / "ref.npy"
    meta = dict(frame="tests", shape_zyx=list(shape), origin_xyz=[0] * 3, spacing_xyz=[1] * 3)
    save_field(path, np.zeros(shape), meta, {"converged": True}, step=np.nextafter(1.0, 2.0))
    opts = dict(
        halo=1,
        sweeps=1,
        sheet_step=1,
        metadata={"frame": "tests"},
        external_reference=path,
        external_metadata=path.with_suffix(".npy.json"),
    )
    with pytest.raises(ValueError, match="exact external reference sheet_step"):
        run_pilot_arrays(np.zeros((*shape, 3)), np.ones(shape), [1] * 3, field_atol_turns=1, **opts)
    _, _, _, legacy = run_pilot_arrays(np.zeros((*shape, 3)), np.ones(shape), [1] * 3, **opts)
    assert legacy["status"] == "PASS"
