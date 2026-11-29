"""Persisted values retain their exact IEEE meaning when a solver enables denormal flushing."""

import hashlib
import json
import os
import subprocess
import sys
from fractions import Fraction
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


@pytest.mark.parametrize("endian", ["<", ">"])
@pytest.mark.parametrize("width,fraction_bits,exponent_bits", [(4, 23, 8), (8, 52, 11)])
def test_ieee_decoder_handles_storage_formats(monkeypatch, endian, width, fraction_bits, exponent_bits):
    monkeypatch.syspath_prepend(str(SCRIPTS))
    from certificate_inputs import ieee_rational

    mask = (1 << exponent_bits) - 1
    bias = mask // 2
    sign = 1 << (fraction_bits + exponent_bits)
    tiny = Fraction(1, 1 << (bias + fraction_bits - 1))
    positive = [
        (0, 0),
        (1, tiny),
        ((1 << fraction_bits) - 1, ((1 << fraction_bits) - 1) * tiny),
        (1 << fraction_bits, (1 << fraction_bits) * tiny),
        (bias << fraction_bits, 1),
        ((mask << fraction_bits) - 1, ((2 << fraction_bits) - 1) << (bias - fraction_bits)),
    ]
    for raw, expected in positive:
        for signed, result in [(raw, expected), (raw | sign, -expected)]:
            scalar = np.array([signed], dtype=f"{endian}u{width}").view(f"{endian}f{width}")[0]
            assert ieee_rational(scalar) == result
    for invalid in [mask << fraction_bits, (mask << fraction_bits) | sign, (mask << fraction_bits) | 1]:
        scalar = np.array([invalid], dtype=f"{endian}u{width}").view(f"{endian}f{width}")[0]
        with pytest.raises(ValueError, match="nonfinite"):
            ieee_rational(scalar)


def operand(tmp_path, name, values):
    path = tmp_path / name
    np.save(path, values)
    return {"path": name, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


@pytest.mark.parametrize("mode", ["owner", "single", "robust", "arrival", "grid", "valid", "checkpoint"])
def test_subnormal_certificate_verdict_under_flush_to_zero(tmp_path, mode):
    # Isolate floating-point settings from the rest of the test process.
    shape = [1, 1, 1]
    tiny = np.array([1], dtype=">u4").view(">f4").reshape(shape)
    spec = {"shape_zyx": shape, "anchors": [[0, 0]], "observations": []}
    request = {"version": 1, "property": "exact_minimum"}
    args = []
    if mode == "valid":
        spec["anchors"][0][1] = str(Fraction(1, 2**149))
    if mode in ("owner", "valid", "grid"):
        args += ["--block-nodes", "1"]
    if mode == "robust":
        spec["observations"] = [{"weight": 1, "target": 0, "terms": [[0, 1]], "loss": "square"}]
        request.update(property="robust_energy_gap", energy_budget=0)
        witness = tmp_path / "witness.json"
        witness.write_text(json.dumps({"reference": [0], "reference_centers": {}, "candidate_centers": {}}))
        args += ["--optimum", str(witness)]
    elif mode == "arrival":
        spec = {"shape_zyx": shape, "seeds": [0], "rays": []}
        request.update(property="arrival_max_error", tolerance=0)
    elif mode == "grid":
        shape = [1, 1, 2]
        # The declared x gradient and weights are the smallest positive FP32.
        # Only the first CT voxel is zero; flushing CT would add a spurious second anchor.
        target_bits = np.zeros((*shape, 3), dtype=">u4")
        target_bits[..., 0] = 1
        spec = {
            "shape_zyx": shape,
            "grid": {
                "spacing_xyz": [1, 1, 1],
                "target": operand(tmp_path, "target.npy", target_bits.view(">f4")),
                "weights": operand(tmp_path, "weight.npy", np.ones(shape, dtype=">u4").view(">f4")),
                "ct": {
                    "volume": operand(tmp_path, "ct.npy", np.array([0, 1], dtype=">u4").view(">f4").reshape(shape)),
                    "black": 0,
                    "exterior_faces": ["x_min", "x_max"],
                    "anchor": 0,
                },
            },
        }
        tiny = np.zeros(shape, dtype=np.float32)
    spec_path, request_path, field, bundle = (
        tmp_path / name for name in ("spec.json", "request.json", "field.npy", "bundle.zip")
    )
    spec_path.write_text(json.dumps(spec))
    request["spec_sha256"] = hashlib.sha256(spec_path.read_bytes()).hexdigest()
    request_path.write_text(json.dumps(request))
    if mode == "checkpoint":
        from field_store import BlockStore

        field = tmp_path / "store"
        with BlockStore(field, shape, 1, {}) as store:
            store.commit((0, 0, 0), tiny, {}, exact_mask=np.ones(shape, dtype=bool))
    else:
        np.save(field, tiny)
    program = """
import sys, torch
import certify_field
if not torch.set_flush_denormal(True):
    sys.exit(77)
sys.exit(certify_field.main(sys.argv[1:]))
"""
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            program,
            str(spec_path),
            str(field),
            "--request",
            str(request_path),
            "--request-sha256",
            hashlib.sha256(request_path.read_bytes()).hexdigest(),
            "--publish",
            str(bundle),
            *args,
        ],
        env={**os.environ, "PYTHONPATH": os.pathsep.join([str(SCRIPTS), os.environ.get("PYTHONPATH", "")])},
        capture_output=True,
        text=True,
        timeout=90,
    )
    if result.returncode == 77:
        pytest.skip("This processor cannot enable denormal flushing")
    if mode == "checkpoint":
        assert result.returncode != 0 and "require gradual underflow" in result.stderr
        assert not bundle.exists()
        return
    passed = mode == "valid"
    assert result.returncode == (0 if passed else 1), result.stderr + result.stdout
    receipt = json.loads(result.stdout)
    assert receipt["certified"] is passed and bundle.exists() is passed
    if passed:
        with ZipFile(bundle) as published:
            assert published.read("field.npy") == field.read_bytes()
            assert receipt["field_sha256"] == hashlib.sha256(published.read("field.npy")).hexdigest()
