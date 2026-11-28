"""Certify CPU solver outputs from their persisted binary64 words with the Lean kernel."""

import subprocess
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix

from field_constraints import QuadraticConstraints
from field_solver import solve_field

PROJECT = Path(__file__).resolve().parents[1]
FIXTURE = Path(__file__).with_name("fixtures") / "AnchoredSolutions.lean"


def solve_observations(anchor, weight, edge_target=1):
    shape = (1, 1, 2)
    gradient = np.zeros((*shape, 3))
    gradient[..., 0] = edge_target
    field, status = solve_field(
        gradient,
        np.ones(shape),
        fixed=None if anchor is None else np.array([anchor, np.nan]).reshape(shape),
        constraints=QuadraticConstraints(csr_matrix([[0, 1]]), weights=weight, targets=2),
        dtype="float64",
        device="cpu",
        rtol=1e-12,
    )
    assert status["converged"], status
    return field


def saved_words(path, field):
    np.save(path, field, allow_pickle=False)
    loaded = np.load(path, allow_pickle=False)
    assert loaded.dtype == np.float64 and loaded.shape == (1, 1, 2) and np.isfinite(loaded).all()
    first, second = loaded.astype("<f8", copy=False).view("<u8").ravel()
    return f"saved {int(first)} {int(second)} (by decide)"


def test_saved_binary64_fields_satisfy_independent_anchored_objectives(tmp_path):
    exact = saved_words(tmp_path / "exact.npy", solve_observations(anchor=1, weight=1))
    absolute = saved_words(tmp_path / "absolute.npy", solve_observations(anchor=None, weight=1, edge_target=0))
    rounded_path = tmp_path / "rounded.npy"
    rounded = saved_words(rounded_path, solve_observations(anchor=0, weight=2))
    displaced_field = np.load(rounded_path, allow_pickle=False)
    displaced_field[0, 0, 1] += 1
    displaced = saved_words(tmp_path / "displaced.npy", displaced_field)

    # Only the candidates below come from Python. The objectives, witness and budget are fixed in Lean.
    proofs = f"""
open AnchoredSolutions WindingPilot.Optimality WindingPilot.DualBound
def exactCandidate := {exact}
def roundedCandidate := {rounded}
def displacedCandidate := {displaced}
def absoluteCandidate := {absolute}

example : WithinBudget absoluteProblem absoluteCandidate zeroBudget :=
  (acceptsVolume_sound 1 1 2 absoluteProblem absoluteCandidate zeroFlux zeroBudget (by decide)).2.2
example : acceptsVolume 1 1 2 {{absoluteProblem with nodes := []}} absoluteCandidate zeroFlux zeroBudget = false := by decide
example : acceptsVolume 1 1 2 {{absoluteProblem with nodes := [0, 0]}} absoluteCandidate zeroFlux zeroBudget = false := by decide

example : Feasible (problem 1 1) exactCandidate ∧ ∀ y : QField, Feasible (problem 1 1) y →
    ((y.den : Int) * y.den) * objectiveNumerator (problem 1 1) exactCandidate ≤
      ((exactCandidate.den : Int) * exactCandidate.den) * objectiveNumerator (problem 1 1) y :=
  (checkVolume_sound 1 1 2 (problem 1 1) exactCandidate (by decide)).2.2
example : WithinBudget (problem 0 2) roundedCandidate budget :=
  accepts_sound (problem 0 2) roundedCandidate witness budget (by decide)
example : accepts (problem 0 2) displacedCandidate witness budget = false := by decide
"""
    script = tmp_path / "SavedFields.lean"
    script.write_text(FIXTURE.read_text() + proofs)
    check = subprocess.run(
        ["lake", "env", "lean", "-DwarningAsError=true", str(script)],
        cwd=PROJECT,
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert check.returncode == 0, check.stdout + check.stderr
