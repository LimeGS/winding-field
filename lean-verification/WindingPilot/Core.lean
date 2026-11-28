import WindingPilot.Search

namespace WindingPilot

abbrev Pair := Nat × Nat
def RowMonotone (m : Nat) (eligible : Nat → Nat → Bool) : Prop :=
  ∀ i j k, i < j → j ≤ k → k < m → eligible i j = true → eligible i k = true

def start (m : Nat) (eligible : Nat → Nat → Bool) (i : Nat) : Nat :=
  lowerBound (eligible i) (i + 1) m
def count (m : Nat) (eligible : Nat → Nat → Bool) (i : Nat) : Nat :=
  m - start m eligible i
def rowPrefix (m : Nat) (eligible : Nat → Nat → Bool) : Nat → Nat
  | 0 => 0
  | n + 1 => rowPrefix m eligible n + count m eligible n
def total (m : Nat) (eligible : Nat → Nat → Bool) : Nat := rowPrefix m eligible (m - 1)
def starts (m : Nat) (eligible : Nat → Nat → Bool) : List Nat :=
  (List.range (m - 1)).map (start m eligible)
def counts (m : Nat) (eligible : Nat → Nat → Bool) : List Nat :=
  (List.range (m - 1)).map (count m eligible)
def prefixes (m : Nat) (eligible : Nat → Nat → Bool) : List Nat :=
  (List.range (m - 1 + 1)).map (rowPrefix m eligible)

/-- Independent dense row: the two input ranges precede filtering. -/
def referenceRow (m : Nat) (eligible : Nat → Nat → Bool) (i : Nat) : List Pair :=
  ((List.range m).filter (fun j => decide (i < j) && eligible i j)).map (i, ·)
def referenceRows (m : Nat) (eligible : Nat → Nat → Bool) (n : Nat) : List Pair :=
  (List.range n).flatMap (referenceRow m eligible)
def referencePairs (m : Nat) (eligible : Nat → Nat → Bool) : List Pair :=
  referenceRows m eligible m

def rowIndex (m : Nat) (eligible : Nat → Nat → Bool) (r : Nat) : Nat :=
  lowerBound (fun i => decide (r < rowPrefix m eligible (i + 1))) 0 (m - 1)
def unrank (m : Nat) (eligible : Nat → Nat → Bool) (r : Nat) : Option Pair :=
  if r < total m eligible then
    let i := rowIndex m eligible r
    some (i, start m eligible i + (r - rowPrefix m eligible i))
  else none
def select (m : Nat) (eligible : Nat → Nat → Bool) (R : List Nat) : List (Option Pair) :=
  R.map (unrank m eligible)

theorem start_spec (hmono : RowMonotone m e) (hi : i < m) :
    i + 1 ≤ start m e i ∧ start m e i ≤ m ∧
    ∀ j, i < j → j < m → (e i j = true ↔ start m e i ≤ j) := by
  have h := lowerBound_spec (e i) (i + 1) m (by omega) (by
    intro a b ha hab hb hp; exact hmono i a b (by omega) hab hb hp)
  exact ⟨h.1, h.2.1, fun j hj hm => h.2.2 j (by omega) hm⟩

theorem prefix_zero : rowPrefix m e 0 = 0 := rfl
theorem prefix_succ : rowPrefix m e (n + 1) = rowPrefix m e n + count m e n := rfl
theorem prefix_mono (h : a ≤ b) : rowPrefix m e a ≤ rowPrefix m e b := by
  induction b with
  | zero =>
    have : a = 0 := by omega
    subst a
    exact Nat.le_refl _
  | succ b ih =>
    by_cases hab : a ≤ b
    · have := ih hab; simp only [rowPrefix]; omega
    · have : a = b + 1 := by omega
      subst a
      exact Nat.le_refl _

theorem filter_range_suffix (s n : Nat) :
    (List.range n).filter (fun j => decide (s ≤ j)) = List.range' s (n - s) := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.filter_append, ih]
    by_cases h : s ≤ n
    · simp only [List.filter_cons, decide_eq_true h, Bool.true_eq, ↓reduceIte,
        List.filter_nil]
      have hn : n + 1 - s = (n - s) + 1 := by omega
      rw [hn, List.range'_1_concat]
      have he : s + (n - s) = n := by omega
      simp [he]
    · have hn : n - s = 0 := by omega
      have hn' : n + 1 - s = 0 := by omega
      simp [h, hn, hn']

theorem referenceRow_eq (hmono : RowMonotone m e) (hi : i < m) :
    referenceRow m e i = (List.range' (start m e i) (count m e i)).map (i, ·) := by
  have hs := start_spec hmono hi
  unfold referenceRow count
  congr 1
  rw [← filter_range_suffix]
  apply List.filter_congr
  intro j hj
  have jm : j < m := List.mem_range.mp hj
  apply Bool.eq_iff_iff.mpr
  simp only [Bool.and_eq_true, decide_eq_true_eq]
  constructor
  · intro ⟨hij, he⟩; exact (hs.2.2 j hij jm).mp he
  · intro hsj
    have hij : i < j := by omega
    exact ⟨hij, (hs.2.2 j hij jm).mpr hsj⟩

theorem referenceRow_length (hmono : RowMonotone m e) (hi : i < m) :
    (referenceRow m e i).length = count m e i := by
  rw [referenceRow_eq hmono hi]; simp

theorem referenceRows_succ : referenceRows m e (n + 1) =
    referenceRows m e n ++ referenceRow m e n := by
  simp [referenceRows, List.range_succ, List.flatMap_append]

theorem prefix_exact (hmono : RowMonotone m e) (hn : n ≤ m) :
    rowPrefix m e n = (referenceRows m e n).length := by
  induction n with
  | zero => simp [rowPrefix, referenceRows]
  | succ n ih =>
    rw [prefix_succ, referenceRows_succ, List.length_append,
      ← referenceRow_length hmono (by omega), ih (by omega)]

theorem last_count_zero (hmono : RowMonotone m e) (hm : 0 < m) :
    count m e (m - 1) = 0 := by
  have hs := start_spec hmono (i := m - 1) (by omega)
  unfold count; omega

theorem total_eq_prefix_m (hmono : RowMonotone m e) : total m e = rowPrefix m e m := by
  cases m with
  | zero => rfl
  | succ n =>
    have hz := last_count_zero hmono (by omega)
    simp only [Nat.add_sub_cancel] at hz
    simp [total, prefix_succ, hz]

theorem total_eq_reference_length (hmono : RowMonotone m e) :
    total m e = (referencePairs m e).length := by
  rw [total_eq_prefix_m hmono, prefix_exact hmono (Nat.le_refl m)]
  rfl

theorem sum_append_nat (xs ys : List Nat) : (xs ++ ys).sum = xs.sum + ys.sum := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih, Nat.add_assoc]

theorem prefix_sum (n : Nat) : rowPrefix m e n =
    ((List.range n).map (count m e)).sum := by
  induction n with
  | zero => rfl
  | succ n ih => simp [rowPrefix, List.range_succ, ih, sum_append_nat]

theorem total_sum : total m e = (counts m e).sum := prefix_sum (m - 1)

theorem prefixes_length : (prefixes m e).length = (counts m e).length + 1 := by
  simp [prefixes, counts]

theorem reference_zero (e : Nat → Nat → Bool) : referencePairs 0 e = [] := rfl
theorem reference_one (e : Nat → Nat → Bool) : referencePairs 1 e = [] := by
  simp [referencePairs, referenceRows, referenceRow, List.range_succ]
theorem total_zero (e : Nat → Nat → Bool) : total 0 e = 0 := rfl
theorem total_one (e : Nat → Nat → Bool) : total 1 e = 0 := rfl

end WindingPilot
