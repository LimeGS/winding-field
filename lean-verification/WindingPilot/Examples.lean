import WindingPilot.Properties

namespace WindingPilot

def allEligible : Nat → Nat → Bool := fun _ _ => true
def noEligible : Nat → Nat → Bool := fun _ _ => false
def uneven : Nat → Nat → Bool := fun i j =>
  decide (([5, 3, 5, 4][i]?.getD 5) ≤ j)
def nearEight (first : Nat) : Nat → Nat → Bool := fun i j =>
  decide (([first, 2, 3, 4][i]?.getD 5) ≤ j)

-- Guarded equation rewriting creates kernel-checked proofs, not native evaluation.
macro "check_example" : tactic => `(tactic|
  simp (config := {maxDischargeDepth := 20}) [starts, counts, prefixes, total, rowPrefix, count, start, unrank,
    rowIndex, select, lowerBound_done, lowerBound_true, lowerBound_false,
    uneven, nearEight, allEligible, noEligible,
    referencePairs, referenceRows, referenceRow, List.range_succ])

theorem example_zero : referencePairs 0 allEligible = [] ∧
    total 0 allEligible = 0 ∧ prefixes 0 allEligible = [0] ∧
    select 0 allEligible [0, 1] = [none, none] := by check_example
theorem example_one : referencePairs 1 allEligible = [] ∧
    starts 1 allEligible = [] ∧ total 1 allEligible = 0 := by check_example
theorem example_no_eligible : total 5 noEligible = 0 ∧
    starts 5 noEligible = [5, 5, 5, 5] ∧ prefixes 5 noEligible = [0, 0, 0, 0, 0] := by check_example
theorem example_all_eligible : referencePairs 4 allEligible =
    [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)] ∧
    total 4 allEligible = 6 ∧
    select 4 allEligible [0, 5] = [some (0, 1), some (2, 3)] := by check_example
theorem example_nonmonotone_starts : starts 5 uneven = [5, 3, 5, 4] ∧
    counts 5 uneven = [0, 2, 0, 1] ∧ prefixes 5 uneven = [0, 0, 2, 2, 3] ∧
    referencePairs 5 uneven = [(1, 3), (1, 4), (3, 4)] ∧
    select 5 uneven [0, 2, 1, 1, 3, 9] =
      [some (1, 3), some (3, 4), some (1, 4), some (1, 4), none, none] := by check_example
theorem example_empty_last : starts 4 (fun i _ => decide (i = 0)) = [1, 4, 4] ∧
    prefixes 4 (fun i _ => decide (i = 0)) = [0, 3, 3, 3] ∧
    unrank 4 (fun i _ => decide (i = 0)) 2 = some (0, 3) := by check_example
theorem example_seven : total 5 (nearEight 4) = 7 ∧
    (select 5 (nearEight 4) (List.range 7)).length = 7 := by check_example
theorem example_eight : total 5 (nearEight 3) = 8 ∧
    (select 5 (nearEight 3) (List.range 8)).length = 8 := by check_example
theorem example_nine : total 5 (nearEight 2) = 9 ∧
    select 5 (nearEight 2) [0, 1, 2, 3, 4, 5, 6, 8] =
      [some (0, 2), some (0, 3), some (0, 4), some (1, 2),
       some (1, 3), some (1, 4), some (2, 3), some (3, 4)] := by check_example

theorem example_uneven_monotone : RowMonotone 5 uneven := by
  intro i j k _ hjk _ he
  simp only [uneven, decide_eq_true_eq] at *
  omega

theorem example_policy_seven : SamplingPolicy (total 5 (nearEight 4)) (List.range 7) := by
  rw [example_seven.1]
  simp [SamplingPolicy]

theorem example_policy_eight : SamplingPolicy (total 5 (nearEight 3)) (List.range 8) := by
  rw [example_eight.1]
  simp [SamplingPolicy]

theorem example_policy_nine : SamplingPolicy (total 5 (nearEight 2)) [0, 1, 2, 3, 4, 5, 6, 8] := by
  rw [example_nine.1]
  simp [SamplingPolicy, List.pairwise_cons, List.nodup_cons]

end WindingPilot
