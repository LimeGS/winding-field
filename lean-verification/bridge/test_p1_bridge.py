"""Empirical correspondence only: no claim about Python/NumPy/IEEE-754 proofs."""

import importlib
import json
import platform
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

PILOT = Path(__file__).resolve().parents[1]
ROOT = PILOT.parent
SEED = 20261104


def run_batch(cases):
    executable = PILOT / ".lake/build/bin/pilot_bridge"
    assert executable.is_file(), "Missing Lean bridge: run lake build in lean-verification (never skip this check)"
    result = subprocess.run(
        [str(executable)],
        input="".join(json.dumps(case) + "\n" for case in cases),
        text=True,
        capture_output=True,
        check=True,
        timeout=120,
    )
    outputs = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(outputs) == len(cases), result.stdout
    return outputs


def dense_reference(table):
    m = len(table)
    i, j = np.triu_indices(m, 1)
    keep = table[i, j]
    return np.stack((i[keep], j[keep]), axis=1).tolist()


def monotone_rows(table):
    for i in range(len(table)):
        row = table[i, i + 1 :]
        assert not np.any(row[:-1] & ~row[1:]), (i, row)


def arclength_cases():
    cases = [np.array(s, dtype=np.float64) for s in ([], [0], [0, 0, 0], [0, 0.1, 0.2], [0, 0.4, 0.7])]
    cases += [np.r_[np.zeros(n), 0.3] for n in (0, 1, 7, 8, 9)]
    cases += [
        np.array([0, np.nextafter(0.3, 0), 0.3, np.nextafter(0.3, 1)]),
        np.array([0, 0.4, np.nextafter(0.7, 0), 0.7, np.nextafter(0.7, 1)]),
    ]
    rng = np.random.default_rng(SEED)
    for _ in range(256):
        m = int(rng.integers(1, 65))
        increments = rng.choice([0.0, 0.0001, 0.01, 0.1, 0.3, 1.0], m - 1)
        cases.append(np.r_[0.0, np.cumsum(increments, dtype=np.float64)])
    return cases


def test_float64_production_oracle_and_lean_agree():
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "tests"))
    production = importlib.import_module("coherence_pipeline")
    oracle = importlib.import_module("test_fibre_selection")
    assert Path(production.__file__).resolve() == ROOT / "src/coherence_pipeline.py"
    assert Path(oracle.__file__).resolve() == ROOT / "tests/test_fibre_selection.py"
    inputs, expected, populations = [], [], set()
    for case_id, s in enumerate(arclength_cases()):
        m = len(s)
        assert m <= 64 and s.dtype == np.float64
        table = s[None, :] - s[:, None] >= min(0.3, s[-1]) if m else np.empty((0, 0), bool)
        monotone_rows(table)
        reference = dense_reference(table)
        n = len(reference)
        populations.add(n)
        fid = SEED + case_id
        # Historical sampling chooses positions in the eligible dense triangular array.
        ti, tj = np.triu_indices(m, 1)
        dense_positions = np.flatnonzero(table[ti, tj])
        chosen = (
            np.sort(np.random.default_rng(fid).choice(dense_positions, 8, replace=False)) if n > 8 else dense_positions
        )
        ranks = [int(np.flatnonzero(dense_positions == position)[0]) for position in chosen]
        selected = [reference[r] for r in ranks]
        pi, pj = production._sample_arclength_pairs(s, fid)
        assert np.stack((pi, pj), axis=1).tolist() == selected
        if m:
            oi, oj = oracle.legacy_pairs(s, fid)
            assert np.stack((oi, oj), axis=1).tolist() == selected
        assert len(selected) == min(8, n)
        inputs.append(dict(m=m, eligible=table.tolist(), R=ranks))
        expected.append((reference, selected))
    for output, (reference, selected) in zip(run_batch(inputs), expected, strict=True):
        assert output["reference"] == reference
        assert output["total"] == len(reference)
        assert output["selected"] == selected
    assert {0, 1, 7, 8, 9} <= populations
    print(json.dumps(dict(python=platform.python_version(), numpy=np.__version__, seed=SEED, cases=len(inputs))))


def test_nonmonotone_starts_repeated_ranks_and_invalid_domain():
    starts_cases = [[], [1], [5, 3, 5, 4], [5, 5, 5, 5]]
    inputs, expected = [], []
    for starts in starts_cases:
        m = 0 if not starts else 1 if starts == [1] else 5
        table = np.zeros((m, m), bool)
        for i, start in enumerate(starts[: max(0, m - 1)]):
            table[i, start:] = True
        monotone_rows(table)
        reference = dense_reference(table)
        n = len(reference)
        ranks = ([n - 1, 0, 0, *range(n)] if n else []) + [n, n + 1]
        inputs.append(dict(m=m, eligible=table.tolist(), R=ranks))
        expected.append([reference[r] if r < n else None for r in ranks])
    outputs = run_batch(inputs)
    for output, selected in zip(outputs, expected, strict=True):
        assert output["selected"] == selected
    assert outputs[2]["reference"] == [[1, 3], [1, 4], [3, 4]]
    assert outputs[2]["starts"] == [5, 3, 5, 4]
    assert outputs[2]["counts"] == [0, 2, 0, 1]
    assert outputs[2]["prefixes"] == [0, 0, 2, 2, 3]


def test_arbitrary_row_monotone_tables_and_all_eligible():
    rng = np.random.default_rng(SEED + 1)
    inputs, expected = [], []
    for case_id in range(64):
        m = case_id % 33
        table = np.ones((m, m), bool) if case_id < 33 else np.zeros((m, m), bool)
        if case_id >= 33:
            for i in range(m - 1):
                table[i, int(rng.integers(i + 1, m + 1)) :] = True
        monotone_rows(table)
        reference = dense_reference(table)
        ranks = list(range(len(reference)))
        inputs.append(dict(m=m, eligible=table.tolist(), R=ranks))
        expected.append(reference)
    for output, reference in zip(run_batch(inputs), expected, strict=True):
        assert output["reference"] == output["selected"] == reference
        assert output["total"] == len(reference)


@pytest.mark.parametrize(
    "case",
    [
        dict(m=-1, eligible=[], R=[]),
        dict(m=2, eligible=[[False]], R=[]),
        dict(m=1, eligible=[[1]], R=[]),
        dict(m=1, eligible=[[False]], R=[-1]),
        dict(m=1, eligible=[[False]], R=[1.5]),
        dict(m=True, eligible=[[False]], R=[]),
        dict(m=1, eligible=[[False]], R=[True]),
        dict(m=0, eligible=[]),
        dict(m=3, eligible=[[False, True, False], [False] * 3, [False] * 3], R=[]),
    ],
)
def test_bridge_rejects_malformed_or_nonmonotone_input(case):
    executable = PILOT / ".lake/build/bin/pilot_bridge"
    assert executable.is_file(), "Missing Lean bridge: run lake build"
    result = subprocess.run(
        [str(executable)], input=json.dumps(case) + "\n", text=True, capture_output=True, timeout=10
    )
    assert result.returncode == 2, (result.returncode, result.stdout, result.stderr)
    assert "invalid input:" in result.stderr


def test_bridge_rejects_invalid_json():
    executable = PILOT / ".lake/build/bin/pilot_bridge"
    assert executable.is_file(), "Missing Lean bridge: run lake build"
    result = subprocess.run([str(executable)], input="{not json}\n", text=True, capture_output=True, timeout=10)
    assert result.returncode == 2, (result.returncode, result.stdout, result.stderr)
    assert "invalid input:" in result.stderr
