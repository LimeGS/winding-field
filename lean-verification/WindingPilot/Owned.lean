import WindingPilot.Optimality
import Std.Data.TreeMap.Lemmas

namespace WindingPilot.Owned

open WindingPilot.Optimality

/-- A partition covers the global nodes. Feasibility and stationarity use
the same global problem and the same field on every owned coordinate. -/
theorem minimum_of_owned (p : Problem) (x : QField) (owners : List (List Nat))
    (coverage : owners.flatten.Perm p.nodes)
    (fixed : ∀ owner ∈ owners, ∀ i ∈ owner, p.free i = false →
      x.num i * (p.anchors.den : Int) = p.anchors.num i * (x.den : Int))
    (free : ∀ owner ∈ owners, ∀ i ∈ owner, p.free i = true → normalEntry p x i = 0) :
    Feasible p x ∧ ∀ y : QField, Feasible p y →
      ((y.den : Int)*y.den) * objectiveNumerator p x ≤ ((x.den : Int)*x.den) * objectiveNumerator p y := by
  have member (i : Nat) (hi : i ∈ p.nodes) : ∃ owner ∈ owners, i ∈ owner :=
    List.mem_flatten.mp (coverage.mem_iff.mpr hi)
  have hx : Feasible p x := by
    intro i hi h
    obtain ⟨owner, howner, hc⟩ := member i hi
    exact fixed owner howner i hc h
  refine ⟨hx, stationary_global_minimum p x hx ?_⟩
  intro i hi h
  obtain ⟨owner, howner, hc⟩ := member i hi
  exact free owner howner i hc h

open WindingPilot.Galerkin (total total_cons total_add total_zero total_append)

/-- Sparse affine observations use the same integer scaling for every row.
Repeated indices add, including when their coefficients cancel. -/
structure SparseRow where
  weight : Nat
  terms : List (Nat × Int)
  target : Int
  deriving DecidableEq

def sparseCoeff (terms : List (Nat × Int)) (i : Nat) : Int :=
  total terms fun t => if t.1 = i then t.2 else 0

def SparseRow.toRow (s : SparseRow) : Energy.Row :=
  ⟨s.weight, sparseCoeff s.terms, s.target⟩

/-- The global mathematical objective. Only its specification uses full-grid sums. -/
def sparseProblem (n : Nat) (rows : List SparseRow) (free : Nat → Bool)
    (anchors : QField) : Problem :=
  ⟨List.range n, rows.map SparseRow.toRow, free, anchors⟩

def sparseDeviation (x : QField) (s : SparseRow) : Int :=
  total s.terms (fun t => t.2 * x.num t.1) - (x.den : Int) * s.target

theorem singleTerm_response (n j : Nat) (c : Int) (x : QField) :
    total (List.range n) (fun i => (if j = i then c else 0) * x.num i) =
      if j < n then c * x.num j else 0 := by
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, total_append, ih]
    by_cases eq : j = n
    · subst j
      simp
    · by_cases lt : j < n
      · simp [lt, eq, Nat.lt_trans lt (Nat.lt_succ_self n)]
      · have ge : ¬ j < n + 1 := by omega
        simp [lt, eq, ge]

theorem sparse_response (n : Nat) (terms : List (Nat × Int)) (x : QField)
    (closed : (terms.all fun t => decide (t.1 < n)) = true) :
    total (List.range n) (fun i => sparseCoeff terms i * x.num i) =
      total terms (fun t => t.2 * x.num t.1) := by
  induction terms with
  | nil => simp [sparseCoeff, total_zero]
  | cons t ts ih =>
    have ht : t.1 < n := by simpa using (List.all_eq_true.mp closed t (by simp))
    have hts : (ts.all fun u => decide (u.1 < n)) = true :=
      List.all_eq_true.mpr fun u hu => List.all_eq_true.mp closed u (by simp [hu])
    simp only [sparseCoeff, Galerkin.total_cons, Int.add_mul, total_add]
    rw [singleTerm_response, if_pos ht]
    exact congrArg (t.2 * x.num t.1 + ·) (ih hts)

/-- Test the incidence before computing the residual of a row. A cross-owner
row uses the global field on every endpoint, including anchors. -/
def sparseNormal (rows : List SparseRow) (x : QField) (i : Nat) : Int :=
  total rows fun s =>
    let c := sparseCoeff s.terms i
    if c = 0 then 0 else (s.weight : Int) * (sparseDeviation x s * c)

theorem sparseNormal_eq (n : Nat) (rows : List SparseRow) (free : Nat → Bool)
    (anchors x : QField) (i : Nat)
    (closed : (rows.all fun s => s.terms.all fun t => decide (t.1 < n)) = true) :
    sparseNormal rows x i = normalEntry (sparseProblem n rows free anchors) x i := by
  induction rows with
  | nil => rfl
  | cons s ss ih =>
    have hs := List.all_eq_true.mp closed s (by simp)
    have hss : (ss.all fun r => r.terms.all fun t => decide (t.1 < n)) = true :=
      List.all_eq_true.mpr fun r hr => List.all_eq_true.mp closed r (by simp [hr])
    have tail := ih hss
    simp only [sparseNormal, normalEntry, sparseProblem, deviation, List.map_cons,
      Galerkin.total_cons, SparseRow.toRow] at tail ⊢
    rw [tail, sparse_response n s.terms x hs]
    by_cases hc : sparseCoeff s.terms i = 0 <;> simp [hc, sparseDeviation]

abbrev Gradient := Std.TreeMap Nat Int

/-- Add the contributions of a row at its owned endpoints. -/
def scatter (inside : Nat → Bool) (flux : Int) :
    List (Nat × Int) → Gradient → Gradient
  | [], g => g
  | (j, c) :: rest, g =>
    scatter inside flux rest (if inside j then g.insert j (g.getD j 0 + flux * c) else g)

theorem scatter_entry (inside : Nat → Bool) (i : Nat) (hi : inside i = true)
    (flux : Int) (terms : List (Nat × Int)) (g : Gradient) :
    (scatter inside flux terms g).getD i 0 = g.getD i 0 + flux * sparseCoeff terms i := by
  induction terms generalizing g with
  | nil => simp [scatter, sparseCoeff]
  | cons t ts ih =>
    obtain ⟨j, c⟩ := t
    rw [scatter, ih]
    simp only [sparseCoeff, total_cons, Int.mul_add, Prod.fst, Prod.snd]
    by_cases eq : j = i
    · subst j
      simp [hi, Int.add_assoc, Std.TreeMap.getD_insert_self]
    · by_cases hj : inside j <;> simp [eq, hj, Std.TreeMap.getD_insert]

theorem coeff_of_no_incidence (inside : Nat → Bool) (i : Nat) (hi : inside i = true)
    (terms : List (Nat × Int)) (hn : (terms.any fun t => inside t.1) = false) :
    sparseCoeff terms i = 0 := by
  induction terms with
  | nil => rfl
  | cons t ts ih =>
    simp only [List.any_cons, Bool.or_eq_false_iff] at hn
    have neq : t.1 ≠ i := by
      intro eq
      have := hn.1
      simp [eq, hi] at this
    simpa [sparseCoeff, neq] using ih hn.2

/-- Scan the canonical global rows once per owner. Only incident rows need a
residual, and rows with zero weighted residual need no map updates. -/
def accumulate (inside : Nat → Bool) (x : QField) :
    List SparseRow → Gradient → Gradient
  | [], g => g
  | r :: rs, g =>
    let next := if r.terms.any (fun t => inside t.1) then
      let flux := (r.weight : Int) * sparseDeviation x r
      if flux = 0 then g else scatter inside flux r.terms g
    else g
    accumulate inside x rs next

theorem accumulate_entry (inside : Nat → Bool) (i : Nat) (hi : inside i = true)
    (x : QField) (rows : List SparseRow) (g : Gradient) :
    (accumulate inside x rows g).getD i 0 = g.getD i 0 + sparseNormal rows x i := by
  induction rows generalizing g with
  | nil => simp [accumulate, sparseNormal]
  | cons r rs ih =>
    rw [accumulate, ih]
    simp only [sparseNormal, total_cons]
    by_cases inc : (r.terms.any fun t => inside t.1) = true
    · simp only [inc, if_true]
      by_cases zero : (r.weight : Int) * sparseDeviation x r = 0
      · by_cases c : sparseCoeff r.terms i = 0 <;> simp [zero, c, ← Int.mul_assoc]
      · simp only [zero, if_false, scatter_entry inside i hi]
        by_cases c : sparseCoeff r.terms i = 0 <;> simp [c, Int.add_assoc, Int.mul_assoc]
    · have hc := coeff_of_no_incidence inside i hi r.terms (by simpa using inc)
      simp [inc, hc]

/-- Generated owners are consecutive, so all lookups use the sparse map.
For an arbitrary node list, coordinates outside its endpoint interval use
the direct equation. Both branches are proved to evaluate the same gradient. -/
def checkOwner (rows : List SparseRow) (free : Nat → Bool) (anchors x : QField)
    (owner : List Nat) : Bool :=
  let lo := owner.head?.getD 0
  let hi := owner.getLast?.getD 0
  let inside := fun j => decide (lo ≤ j ∧ j ≤ hi)
  let grad := accumulate inside x rows {}
  owner.all fun i =>
    if free i then
      if inside i then decide (grad.getD i 0 = 0) else decide (sparseNormal rows x i = 0)
    else decide (x.num i * (anchors.den : Int) = anchors.num i * (x.den : Int))

theorem checkOwner_eq (rows : List SparseRow) (free : Nat → Bool) (anchors x : QField)
    (owner : List Nat) : checkOwner rows free anchors x owner =
      owner.all (fun i => if free i then decide (sparseNormal rows x i = 0)
        else decide (x.num i * (anchors.den : Int) = anchors.num i * (x.den : Int))) := by
  simp only [checkOwner]
  apply congrArg (List.all owner)
  funext i
  split
  · split
    · rename_i inc
      rw [accumulate_entry _ i inc]
      simp
    · rfl
  · rfl

/-- Every anchor and normal equation is checked against one global input and
one saved candidate. The partition and the support bounds are checked as data. -/
theorem checkOwners_sound (n : Nat) (rows : List SparseRow) (free : Nat → Bool)
    (anchors x : QField) (owners : List (List Nat))
    (closed : (rows.all fun r => r.terms.all fun t => decide (t.1 < n)) = true)
    (coverage : owners.flatten = List.range n)
    (checked : (owners.all (checkOwner rows free anchors x)) = true) :
    Feasible (sparseProblem n rows free anchors) x ∧
      ∀ y : QField, Feasible (sparseProblem n rows free anchors) y →
        ((y.den : Int)*y.den) * objectiveNumerator (sparseProblem n rows free anchors) x ≤
          ((x.den : Int)*x.den) * objectiveNumerator (sparseProblem n rows free anchors) y := by
  apply minimum_of_owned (sparseProblem n rows free anchors) x owners
  · exact coverage ▸ List.Perm.refl _
  · intro owner ho i hi hf
    have ok := List.all_eq_true.mp checked owner ho
    rw [checkOwner_eq] at ok
    have pass := List.all_eq_true.mp ok i hi
    change free i = false at hf
    simpa [hf, sparseProblem] using pass
  · intro owner ho i hi hf
    have ok := List.all_eq_true.mp checked owner ho
    rw [checkOwner_eq] at ok
    have pass := List.all_eq_true.mp ok i hi
    change free i = true at hf
    rw [← sparseNormal_eq n rows free anchors x i closed]
    simpa [hf] using pass

/-- Accumulate squared normal-equation residuals over one owner slice in a single sparse pass. -/
def ownerResidualSq (rows : List SparseRow) (free : Nat → Bool) (x : QField)
    (owner : List Nat) : Int :=
  let lo := owner.head?.getD 0
  let hi := owner.getLast?.getD 0
  let inside := fun j => decide (lo ≤ j ∧ j ≤ hi)
  let grad := accumulate inside x rows {}
  total owner fun i =>
    if free i then
      let g := if inside i then grad.getD i 0 else sparseNormal rows x i
      g * g
    else 0

theorem total_flatten (owners : List (List Nat)) (f : Nat → Int) :
    total owners (fun owner => total owner f) = total owners.flatten f := by
  induction owners with
  | nil => simp
  | cons o os ih => simp [total_cons, total_append, ih]

theorem ownerResidualSq_sound (n : Nat) (rows : List SparseRow) (free : Nat → Bool)
    (anchors x : QField) (owner : List Nat)
    (closed : (rows.all fun r => r.terms.all fun t => decide (t.1 < n)) = true) :
    ownerResidualSq rows free x owner =
      total owner fun i =>
        if free i then
          let g := normalEntry (sparseProblem n rows free anchors) x i
          g * g
        else 0 := by
  unfold ownerResidualSq
  apply Galerkin.total_congr_on
  intro i _hi
  by_cases hf : free i = true
  · simp only [hf, ↓reduceIte]
    have hnorm : (if decide (owner.head?.getD 0 ≤ i ∧ i ≤ owner.getLast?.getD 0) then
        (accumulate (fun j => decide (owner.head?.getD 0 ≤ j ∧ j ≤ owner.getLast?.getD 0)) x rows {}).getD i 0
        else sparseNormal rows x i) = normalEntry (sparseProblem n rows free anchors) x i := by
      split
      · rename_i inc
        rw [accumulate_entry _ i inc]
        simp [sparseNormal_eq n rows free anchors x i closed]
      · exact sparseNormal_eq n rows free anchors x i closed
    rw [hnorm]
  · simp [hf]

theorem ownersResidualSq_global (n : Nat) (rows : List SparseRow) (free : Nat → Bool)
    (anchors x : QField) (owners : List (List Nat))
    (closed : (rows.all fun r => r.terms.all fun t => decide (t.1 < n)) = true)
    (coverage : owners.flatten.Perm (List.range n)) :
    total owners (ownerResidualSq rows free x) =
      total (List.range n) fun i =>
        if free i then
          let g := normalEntry (sparseProblem n rows free anchors) x i
          g * g
        else 0 := by
  rw [Galerkin.total_congr_on owners _ _ (fun owner _ =>
    ownerResidualSq_sound n rows free anchors x owner closed)]
  rw [total_flatten]
  exact Galerkin.total_perm coverage _

end WindingPilot.Owned
