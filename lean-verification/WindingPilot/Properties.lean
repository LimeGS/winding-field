import WindingPilot.Unrank

namespace WindingPilot

def ValidPair (m : Nat) (e : Nat → Nat → Bool) (p : Pair) : Prop :=
  p.1 < p.2 ∧ p.2 < m ∧ e p.1 p.2 = true
def PairLex (p q : Pair) : Prop := p.1 < q.1 ∨ (p.1 = q.1 ∧ p.2 < q.2)

theorem unrank_valid_pair (hmono : RowMonotone m e) (hp : unrank m e r = some p) :
    ValidPair m e p := by
  unfold unrank at hp
  split at hp
  next hr =>
    have he := Option.some.inj hp
    subst p
    have hs := unrank_subtractions_safe hmono hr
    have hi := rowIndex_spec hr
    have ht := start_spec hmono (i := rowIndex m e r) (by omega)
    exact ⟨hs.2.2.2.1, hs.2.2.2.2,
      (ht.2.2 _ hs.2.2.2.1 hs.2.2.2.2).mpr (by omega)⟩
  next => contradiction

theorem select_valid_pairs (hmono : RowMonotone m e)
    (hp : some p ∈ select m e R) : ValidPair m e p := by
  obtain ⟨r, _, hr⟩ := List.mem_map.mp hp
  exact unrank_valid_pair hmono hr

theorem unrank_injective (hr : r < total m e) (hs : s < total m e)
    (he : unrank m e r = unrank m e s) : r = s := by
  simp only [unrank, if_pos hr, if_pos hs, Option.some.injEq, Prod.mk.injEq] at he
  have hrl := (rowIndex_spec hr).2.1
  have hsl := (rowIndex_spec hs).2.1
  have hei := he.1
  rw [hei] at he hrl
  omega

theorem distinct_ranks_distinct_pairs (hr : r < total m e) (hs : s < total m e)
    (hne : r ≠ s) : unrank m e r ≠ unrank m e s := by
  intro he
  exact hne (unrank_injective hr hs he)

theorem rowIndex_mono (hr : r < total m e) (hs : s < total m e) (hrs : r ≤ s) :
    rowIndex m e r ≤ rowIndex m e s := by
  have hri := rowIndex_spec hr
  have hsi := rowIndex_spec hs
  by_cases hh : rowIndex m e r ≤ rowIndex m e s
  · exact hh
  · have hpre := prefix_mono (m := m) (e := e)
      (a := rowIndex m e s + 1) (b := rowIndex m e r) (by omega)
    omega

theorem increasing_ranks_lex (hr : r < total m e) (hs : s < total m e)
    (hrs : r < s) (hp : unrank m e r = some p) (hq : unrank m e s = some q) :
    PairLex p q := by
  simp only [unrank, if_pos hr, Option.some.injEq] at hp
  simp only [unrank, if_pos hs, Option.some.injEq] at hq
  subst p; subst q
  have hi := rowIndex_mono hr hs (by omega)
  have hl := (rowIndex_spec hr).2.1
  unfold PairLex
  simp only [Prod.fst, Prod.snd]
  by_cases he : rowIndex m e r = rowIndex m e s
  · right
    refine ⟨he, ?_⟩
    rw [he] at hl ⊢
    omega
  · left; omega

def triangle : Nat → Nat
  | 0 => 0
  | n + 1 => triangle n + n

theorem triangle_double (n : Nat) : 2 * triangle n = n * (n - 1) := by
  induction n with
  | zero => rfl
  | succ n ih =>
    cases n with
    | zero => rfl
    | succ k =>
      simp only [Nat.add_sub_cancel] at ih ⊢
      simp only [triangle, Nat.mul_add, Nat.add_mul, Nat.mul_one, Nat.one_mul] at *
      omega

theorem triangle_formula (n : Nat) : triangle n = n * (n - 1) / 2 := by
  have := triangle_double n
  omega

theorem count_bound (hmono : RowMonotone m e) (hi : i < m) :
    count m e i ≤ m - (i + 1) := by
  have hs := start_spec hmono hi
  unfold count
  omega

theorem prefix_triangle_bound (hmono : RowMonotone m e) (hn : n ≤ m) :
    rowPrefix m e n + triangle (m - n) ≤ triangle m := by
  induction n with
  | zero => simp [rowPrefix]
  | succ n ih =>
    have hh := ih (by omega)
    have hc := count_bound hmono (i := n) (by omega)
    have he : m - n = (m - (n + 1)) + 1 := by omega
    rw [he, triangle] at hh
    rw [prefix_succ]
    omega

theorem total_triangle_bound (hmono : RowMonotone m e) :
    total m e ≤ m * (m - 1) / 2 := by
  have hh := prefix_triangle_bound hmono (n := m) (Nat.le_refl _)
  simp only [Nat.sub_self, triangle, Nat.add_zero] at hh
  rw [total_eq_prefix_m hmono, ← triangle_formula]
  exact hh

/-- External sampler contract. At most eight: enumerate exactly; above eight:
    exactly eight valid, distinct, increasing ranks. No PRNG assumption. -/
def SamplingPolicy (N : Nat) (R : List Nat) : Prop :=
  if N ≤ 8 then R = List.range N
  else R.length = 8 ∧ (∀ r ∈ R, r < N) ∧ R.Nodup ∧ R.Pairwise (· < ·)

theorem policy_valid (h : SamplingPolicy N R) : ∀ r ∈ R, r < N := by
  unfold SamplingPolicy at h
  split at h
  · subst R
    intro r hr; exact List.mem_range.mp hr
  · exact h.2.1

theorem policy_length (h : SamplingPolicy N R) : R.length = min 8 N := by
  unfold SamplingPolicy at h
  split at h
  next hn => subst R; simp [Nat.min_eq_right hn]
  next hn => rw [h.1, Nat.min_eq_left (by omega)]

theorem policy_output_length (h : SamplingPolicy (total m e) R) :
    (select m e R).length = min 8 (total m e) := by
  rw [select_length]; exact policy_length h

theorem policy_no_invalid (h : SamplingPolicy (total m e) R) :
    none ∉ select m e R := by
  intro hn
  obtain ⟨r, hr, hh⟩ := List.mem_map.mp hn
  have hv := policy_valid h r hr
  simp [unrank, hv] at hh

theorem select_nodup (hv : ∀ r ∈ R, r < total m e) (hn : R.Nodup) :
    (select m e R).Nodup := by
  unfold select List.Nodup
  rw [List.pairwise_map]
  exact List.Pairwise.imp_of_mem (fun ha hb hab =>
    distinct_ranks_distinct_pairs (hv _ ha) (hv _ hb) hab) hn

theorem select_increasing (hv : ∀ r ∈ R, r < total m e) (hi : R.Pairwise (· < ·)) :
    (select m e R).Pairwise (fun p q =>
      ∃ a b, p = some a ∧ q = some b ∧ PairLex a b) := by
  unfold select
  rw [List.pairwise_map]
  apply List.Pairwise.imp_of_mem ?_ hi
  intro r s hr hs hrs
  have hrv := hv r hr
  have hsv := hv s hs
  have hp : unrank m e r = some (rowIndex m e r,
      start m e (rowIndex m e r) + (r - rowPrefix m e (rowIndex m e r))) := by
    simp [unrank, hrv]
  have hq : unrank m e s = some (rowIndex m e s,
      start m e (rowIndex m e s) + (s - rowPrefix m e (rowIndex m e s))) := by
    simp [unrank, hsv]
  exact ⟨_, _, hp, hq, increasing_ranks_lex hrv hsv hrs hp hq⟩

theorem policy_nodup (h : SamplingPolicy N R) : R.Nodup := by
  unfold SamplingPolicy at h
  split at h
  · subst R; exact List.nodup_range
  · exact h.2.2.1

theorem policy_increasing (h : SamplingPolicy N R) : R.Pairwise (· < ·) := by
  unfold SamplingPolicy at h
  split at h
  · subst R; exact List.pairwise_lt_range
  · exact h.2.2.2

theorem policy_selected_nodup (h : SamplingPolicy (total m e) R) :
    (select m e R).Nodup := select_nodup (policy_valid h) (policy_nodup h)

theorem policy_selected_increasing (h : SamplingPolicy (total m e) R) :
    (select m e R).Pairwise (fun p q =>
      ∃ a b, p = some a ∧ q = some b ∧ PairLex a b) :=
  select_increasing (policy_valid h) (policy_increasing h)

end WindingPilot
