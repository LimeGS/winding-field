"""Hard process death must preserve the published Schwarz field and its residual history."""

import json
import os
import signal
import subprocess
import sys
import threading
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from test_block_coarse import field

import block_solver
from block_solver import solve_blocks
from constraint_templates import StencilConstraints
from field_store import BlockStore

SHAPE = (3, 3, 9)
CHUNK = 3
ORDER = [(0, 0, x) for x in range(3)]
ANCHOR = (1, 1, 7)
VALUE = 3.0


def _solve(root, checkpoint, dtype, *, resume=False):
    # Enable read/template/prepared caches and parallel workers only on the restarted process.
    cache = 2**20 if resume else 0
    workers = 2 if resume else 1
    pairs = StencilConstraints.pairs(
        [[1, 1, 1], [1, 0, 0]],
        [ANCHOR[::-1], [7, 2, 2]],
        (0, 0, 0),
        (1, 1, 1),
        SHAPE,
        weight=[5.0, 2.0],
        targets=[0.0, 0.5],
        cache_bytes=cache,
    )
    anchors = np.full(SHAPE, np.nan)
    anchors[ANCHOR] = VALUE

    def observations(lo, hi):
        shape = tuple(hi - lo)
        return np.zeros((*shape, 3), np.float32), np.ones(shape, np.float32), np.ones(shape, bool), {}

    return solve_blocks(
        root,
        SHAPE,
        CHUNK,
        {"case": "restart with a cut pair and nonzero remote anchor"},
        observations,
        origin_xyz=(0, 0, 0),
        spacing_xyz=(1, 1, 1),
        order=ORDER,
        constraints=pairs,
        fixed=lambda lo, hi: anchors[tuple(slice(a, b) for a, b in zip(lo, hi))],
        coarse_factor=2,
        sweeps=4,
        dtype=dtype,
        rtol=1e-5 if dtype == "float32" else 1e-10,
        checkpoint=checkpoint,
        colours=8 if checkpoint == "sweep" else 0,
        coarse_workers=workers,
        read_workers=workers,
        local_workers=workers if checkpoint == "sweep" else 1,
        cache_bytes=cache,
        prepared_cache_bytes=cache,
        resume=resume,
    )


def _kill_after_commit(root, checkpoint, dtype):
    commit = BlockStore.commit

    def interrupt(store, key, values, progress, *args, **kwargs):
        result = commit(store, key, values, progress, *args, **kwargs)
        # In sweep mode blocks 0 and 2 share the first colour: the first is dirty in RAM
        # and the second has yet to commit. Only the prior sweep's chunks are durable.
        crash_sweep = 2 if checkpoint == "sweep" else 1
        if progress["sweep"] == crash_sweep and progress["next_block"] == 1:
            os.kill(os.getpid(), signal.SIGKILL)
        return result

    with patch.object(BlockStore, "commit", interrupt):
        _solve(root, checkpoint, dtype)


@pytest.mark.parametrize("checkpoint", ["block", "sweep"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_sigkill_resume_matches_uninterrupted_schwarz(tmp_path, checkpoint, dtype):
    recovered = tmp_path / "recovered"
    child = subprocess.run(
        [sys.executable, __file__, str(recovered), checkpoint, dtype],
        env={**os.environ, "PYTHONPATH": os.pathsep.join(sys.path)},
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert child.returncode == -signal.SIGKILL, child.stderr

    durable = json.loads((recovered / "CHECKPOINT.json").read_bytes())
    cursor = durable["progress"]
    assert cursor["sweep"] == 1
    assert cursor["next_block"] == (1 if checkpoint == "block" else len(ORDER))
    assert len(durable["chunks"]) == cursor["next_block"]
    assert cursor["coarse"]["sweep"] == (1 if checkpoint == "block" else 2)
    # Six unit-grid neighbours of the anchor have residual +3, the pinned pair's
    # free endpoint has +15, and the remaining pair adds +1 and -1 at separate nodes.
    reference_norm = np.sqrt(281.0)
    if checkpoint == "block":
        assert cursor["coarse"]["residual_norm"] == pytest.approx(reference_norm)
    assert cursor["coarse"]["residual_norm"] == pytest.approx(reference_norm * cursor["coarse"]["relative_residual"])
    assert cursor["coarse_operator"]["reference_residual_norm"] == pytest.approx(reference_norm)

    straight = tmp_path / "straight"
    assert _solve(straight, checkpoint, dtype)["status"] == "SWEEP_BUDGET_REACHED"
    receipt = _solve(recovered, checkpoint, dtype, resume=True)
    assert receipt["status"] == "SWEEP_BUDGET_REACHED"
    assert receipt["cache_stats"]["hits"] > 0
    assert receipt["prepared_cache_stats"]["hits"] > 0

    expected, baseline = field(straight)
    actual, resumed = field(recovered)
    np.testing.assert_array_equal(actual, expected)
    assert {k: v["sha256"] for k, v in resumed["chunks"].items()} == {
        k: v["sha256"] for k, v in baseline["chunks"].items()
    }
    assert abs(actual[ANCHOR] - VALUE) <= resumed["chunks"]["0-0-2"]["quantization_max"]
    assert resumed["progress"]["coarse"]["residual_norm"] == baseline["progress"]["coarse"]["residual_norm"]
    history = resumed["progress"]["completed_sweeps"]
    assert len(history) == 4
    assert [s["relative_residual"] for s in history] == [
        s["relative_residual"] for s in baseline["progress"]["completed_sweeps"]
    ]


def _kill_after_second_generation(root):
    original_publish = block_solver._save_coarse_generation
    original_flush = BlockStore._write_back
    blocked = threading.Event()
    published = 0

    def slow_disk(store, *args):
        if threading.current_thread().name.startswith("field-flush"):
            blocked.set()
            threading.Event().wait(30)
        return original_flush(store, *args)

    def interrupt(path, correction):
        nonlocal published
        generation = original_publish(path, correction)
        published += 1
        if published == 2:
            assert blocked.wait(3)
            os.kill(os.getpid(), signal.SIGKILL)
        return generation

    with (
        patch.object(BlockStore, "_write_back", slow_disk),
        patch.object(block_solver, "_save_coarse_generation", interrupt),
    ):
        _solve(root, "sweep", "float64")


def test_crash_between_correction_and_manifest_preserves_previous_checkpoint(tmp_path):
    root = tmp_path / "crashed"
    child = subprocess.run([sys.executable, __file__, str(root), "generation"], timeout=60)
    assert child.returncode == -signal.SIGKILL
    pending = json.loads((root / "CHECKPOINT.json").read_text())["progress"]
    assert (pending["sweep"], pending["next_block"]) == (1, 0)
    assert (root / pending["coarse"]["correction_file"]).is_file()
    assert len(list(root.glob("COARSE_CORRECTION.*.npy"))) == 2

    assert _solve(root, "sweep", "float64", resume=True)["status"] == "SWEEP_BUDGET_REACHED"
    _solve(tmp_path / "baseline", "sweep", "float64")
    np.testing.assert_array_equal(field(root)[0], field(tmp_path / "baseline")[0])
    assert len(list(root.glob("COARSE_CORRECTION.*.npy"))) == 1


if __name__ == "__main__":
    if sys.argv[2] == "generation":
        _kill_after_second_generation(Path(sys.argv[1]))
    else:
        _kill_after_commit(Path(sys.argv[1]), sys.argv[2], sys.argv[3])
