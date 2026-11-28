import Std

namespace WindingPilot

/-- First true position in a false-then-true interval, or its exclusive end.
    The executable recursion is justified by the interval width. -/
def lowerBound (p : Nat → Bool) (lo hi : Nat) : Nat :=
  if h : lo < hi then
    let mid := lo + (hi - lo) / 2
    if p mid then lowerBound p lo mid else lowerBound p (mid + 1) hi
  else lo
termination_by hi - lo
decreasing_by all_goals simp_wf; omega

theorem lowerBound_spec (p : Nat → Bool) (lo hi : Nat) (h : lo ≤ hi)
    (mono : ∀ a b, lo ≤ a → a ≤ b → b < hi → p a = true → p b = true) :
    lo ≤ lowerBound p lo hi ∧ lowerBound p lo hi ≤ hi ∧
    ∀ j, lo ≤ j → j < hi → (p j = true ↔ lowerBound p lo hi ≤ j) := by
  rw [lowerBound]
  split
  next hh =>
    let mid := lo + (hi - lo) / 2
    have ml : lo ≤ mid := by dsimp [mid]; omega
    have mh : mid < hi := by dsimp [mid]; omega
    dsimp only
    split
    next hp =>
      have ih := lowerBound_spec p lo mid ml (by
        intro a b ha hab hb hp; exact mono a b ha hab (by omega) hp)
      dsimp [mid] at ih
      refine ⟨ih.1, by omega, ?_⟩
      intro j hj hjh
      by_cases jm : j < mid
      · exact ih.2.2 j hj jm
      · have pj := mono mid j ml (by omega) hjh hp
        exact ⟨fun _ => by omega, fun _ => pj⟩
    next hp =>
      have ih := lowerBound_spec p (mid + 1) hi (by omega) (by
        intro a b ha hab hb hp; exact mono a b (by omega) hab hb hp)
      dsimp [mid] at ih
      refine ⟨by omega, ih.2.1, ?_⟩
      intro j hj hjh
      by_cases jm : mid < j
      · exact ih.2.2 j (by omega) hjh
      · constructor
        · intro pj
          have := mono j mid hj (by omega) mh pj
          contradiction
        · intro hs; omega
  next hh =>
    refine ⟨by omega, by omega, ?_⟩
    intro j hj hjh; omega
termination_by hi - lo
decreasing_by all_goals simp_wf; dsimp [mid] at *; omega

theorem lowerBound_done (h : hi ≤ lo) : lowerBound p lo hi = lo := by
  rw [lowerBound, dif_neg (by omega)]

theorem lowerBound_true (h : lo < hi) (hp : p (lo + (hi - lo) / 2) = true) :
    lowerBound p lo hi = lowerBound p lo (lo + (hi - lo) / 2) := by
  rw [lowerBound, dif_pos h, if_pos hp]

theorem lowerBound_false (h : lo < hi) (hp : p (lo + (hi - lo) / 2) = false) :
    lowerBound p lo hi = lowerBound p (lo + (hi - lo) / 2 + 1) hi := by
  rw [lowerBound, dif_pos h, if_neg (by simp [hp])]

end WindingPilot
