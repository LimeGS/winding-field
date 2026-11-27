import WindingPilot.Core

namespace WindingPilot

/-- Strict upper-bound search skips arbitrary runs of repeated prefixes. -/
theorem rowIndex_spec (hr : r < total m e) :
    rowIndex m e r < m - 1 ∧
    rowPrefix m e (rowIndex m e r) ≤ r ∧
    r < rowPrefix m e (rowIndex m e r + 1) := by
  have hs := lowerBound_spec (fun i => decide (r < rowPrefix m e (i + 1)))
    0 (m - 1) (Nat.zero_le _) (by
      intro a b _ hab _ ha
      simp only [decide_eq_true_eq] at *
      have hh := prefix_mono (m := m) (e := e) (a := a + 1) (b := b + 1) (by omega)
      omega)
  change 0 ≤ rowIndex m e r ∧ rowIndex m e r ≤ m - 1 ∧
    ∀ j, 0 ≤ j → j < m - 1 →
      (decide (r < rowPrefix m e (j + 1)) = true ↔ rowIndex m e r ≤ j) at hs
  have hm : 0 < m - 1 := by
    by_cases h : 0 < m - 1
    · exact h
    · have hz : m - 1 = 0 := by omega
      simp [total, hz, rowPrefix] at hr
  have hp : r < rowPrefix m e (m - 1 - 1 + 1) := by
    have : m - 1 - 1 + 1 = m - 1 := by omega
    simpa [this, total] using hr
  have hw := (hs.2.2 (m - 1 - 1) (Nat.zero_le _) (by omega)).mp (by
    simpa only [decide_eq_true_eq] using hp)
  have hi : rowIndex m e r < m - 1 := by omega
  refine ⟨hi, ?_, ?_⟩
  · by_cases hz : rowIndex m e r = 0
    · simp [hz, rowPrefix]
    · have hh := hs.2.2 (rowIndex m e r - 1) (Nat.zero_le _) (by omega)
      simp only [decide_eq_true_eq] at hh
      have he : rowIndex m e r - 1 + 1 = rowIndex m e r := by omega
      rw [he] at hh
      omega
  · have hh := (hs.2.2 (rowIndex m e r) (Nat.zero_le _) hi).mpr (Nat.le_refl _)
    simpa only [decide_eq_true_eq] using hh

theorem unrank_subtractions_safe (hmono : RowMonotone m e) (hr : r < total m e) :
    let i := rowIndex m e r
    rowPrefix m e i ≤ r ∧ start m e i ≤ m ∧
    r - rowPrefix m e i < m - start m e i ∧
    i < start m e i + (r - rowPrefix m e i) ∧
    start m e i + (r - rowPrefix m e i) < m := by
  dsimp only
  have hi := rowIndex_spec hr
  have hs := start_spec hmono (i := rowIndex m e r) (by omega)
  have hu := hi.2.2
  rw [prefix_succ] at hu
  unfold count at hu
  omega

theorem referenceRow_get (hmono : RowMonotone m e) (hi : i < m)
    (hk : k < count m e i) :
    (referenceRow m e i)[k]? = some (i, start m e i + k) := by
  rw [referenceRow_eq hmono hi, List.getElem?_map, List.getElem?_range' hk]
  simp

theorem referenceRows_get (hmono : RowMonotone m e) (hn : n ≤ m)
    (hi : i < n) (hl : rowPrefix m e i ≤ r) (hr : r < rowPrefix m e (i + 1)) :
    (referenceRows m e n)[r]? = some (i, start m e i + (r - rowPrefix m e i)) := by
  induction n with
  | zero => omega
  | succ n ih =>
    rw [referenceRows_succ]
    by_cases hin : i < n
    · have hpr := prefix_mono (m := m) (e := e) (a := i + 1) (b := n) (by omega)
      rw [List.getElem?_append_left (by
        rw [← prefix_exact hmono (by omega)]; omega)]
      exact ih (by omega) hin
    · have he : i = n := by omega
      subst i
      rw [List.getElem?_append_right (by
        rw [← prefix_exact hmono (by omega)]; exact hl),
        ← prefix_exact hmono (by omega)]
      apply referenceRow_get hmono (by omega)
      rw [prefix_succ] at hr
      omega

theorem unrank_valid_exact (hmono : RowMonotone m e) (hr : r < total m e) :
    unrank m e r = (referencePairs m e)[r]? := by
  have hi := rowIndex_spec hr
  rw [unrank, if_pos hr]
  exact (referenceRows_get hmono (Nat.le_refl m) (by omega) hi.2.1 hi.2.2).symm

theorem unrank_invalid (hr : total m e ≤ r) : unrank m e r = none := by
  simp [unrank, show ¬r < total m e by omega]

theorem unrank_exact (hmono : RowMonotone m e) (r : Nat) :
    unrank m e r = (referencePairs m e)[r]? := by
  by_cases hr : r < total m e
  · exact unrank_valid_exact hmono hr
  · rw [unrank_invalid (by omega), List.getElem?_eq_none (by
      rw [← total_eq_reference_length hmono]; omega)]

/-- Pointwise list equality preserves input order, duplicates and invalid positions. -/
theorem select_exact (hmono : RowMonotone m e) (R : List Nat) :
    select m e R = R.map (fun r => (referencePairs m e)[r]?) := by
  unfold select
  apply List.map_congr_left
  intro r _
  exact unrank_exact hmono r

theorem select_length (R : List Nat) : (select m e R).length = R.length := by
  simp [select]

theorem row_exists_unique (hr : r < total m e) :
    ∃ i, i < m - 1 ∧ rowPrefix m e i ≤ r ∧ r < rowPrefix m e (i + 1) ∧
      ∀ j, j < m - 1 → rowPrefix m e j ≤ r → r < rowPrefix m e (j + 1) → j = i := by
  have hi := rowIndex_spec hr
  refine ⟨rowIndex m e r, hi.1, hi.2.1, hi.2.2, ?_⟩
  intro j _ hjl hjr
  by_cases hl : j < rowIndex m e r
  · have hh := prefix_mono (m := m) (e := e)
      (a := j + 1) (b := rowIndex m e r) (by omega)
    omega
  · by_cases hg : rowIndex m e r < j
    · have hh := prefix_mono (m := m) (e := e)
        (a := rowIndex m e r + 1) (b := j) (by omega)
      omega
    · omega

end WindingPilot
