import WindingPilot.Owned
import WindingPilot.DualBound
import WindingPilot.ResidualAccuracy
import WindingPilot.FieldValues

namespace WindingPilot.Resistance

open WindingPilot.Galerkin (total total_cons total_nil total_add total_sub total_zero total_zero_on
  total_congr_on total_scale total_scale_right total_append total_perm)
open WindingPilot.Optimality (QField Problem Feasible Stationary deviation normalEntry displacement
  fixed_displacement_zero weighted_normal_dot feasible_normal_dot_zero response_displacement)
open WindingPilot.DualBound (Budget checkFeasible checkFeasible_iff WithinFieldBudget)
open WindingPilot.Owned (SparseRow sparseCoeff sparseProblem sparseNormal_eq ownerResidualSq
  total_flatten ownersResidualSq_global singleTerm_response)

/-- Balanced split tree of sparse rows for O(log R) spanning-step verification. -/
inductive RowTree where
  | leaf (entries : List SparseRow)
  | split (leftSize : Nat) (left right : RowTree)

def RowTree.entry : RowTree → Nat → SparseRow
  | .leaf entries, i => entries[i]?.getD ⟨0, [], 0⟩
  | .split k left right, i => if i < k then left.entry i else right.entry (i - k)

def RowTree.checkedSize : RowTree → Option Nat
  | .leaf entries => some entries.length
  | .split k left right => do
    let l ← left.checkedSize
    let r ← right.checkedSize
    if l = k then some (l + r) else none

def RowTree.flatten : RowTree → List SparseRow
  | .leaf entries => entries
  | .split _ left right => left.flatten ++ right.flatten

theorem rowTree_lookup (tree : RowTree) (m : Nat) (valid : tree.checkedSize = some m) :
    tree.flatten.length = m ∧ ∀ i, tree.entry i = tree.flatten[i]?.getD ⟨0, [], 0⟩ := by
  induction tree generalizing m with
  | leaf entries => exact ⟨Option.some.inj valid, fun _ => rfl⟩
  | split k l r hl hr =>
    cases lhs : l.checkedSize with
    | none => simp [RowTree.checkedSize, lhs] at valid
    | some nl =>
      cases rhs : r.checkedSize with
      | none => simp [RowTree.checkedSize, lhs, rhs] at valid
      | some nr =>
        by_cases eq : nl = k
        · have size : nl + nr = m := by simpa [RowTree.checkedSize, lhs, rhs, eq] using valid
          obtain ⟨llen, lget⟩ := hl nl lhs
          obtain ⟨rlen, rget⟩ := hr nr rhs
          refine ⟨by simpa [RowTree.flatten, llen, rlen] using size, ?_⟩
          intro i
          by_cases smaller : i < k
          · have bound : i < l.flatten.length := by simpa [llen, eq] using smaller
            simp [RowTree.entry, RowTree.flatten, smaller, List.getElem?_append_left bound, lget]
          · have bound : l.flatten.length ≤ i := by omega
            simp [RowTree.entry, RowTree.flatten, smaller, List.getElem?_append_right bound, llen, eq, rget]
        · simp [RowTree.checkedSize, lhs, rhs, eq] at valid

/-- Spanning-forest certificate entry for one node. Roots have `parent = none` (for soft
1-node ground rows at `depth = 1`) or `free = false` (`depth = 0, cumRho = 0`). -/
structure TreeStep where
  parent : Option Nat
  rowIdx : Nat
  depth : Nat
  rho : Nat
  cumRho : Nat
  deriving DecidableEq

/-- Balanced split tree of spanning-forest steps for O(log N) parent lookups. -/
inductive StepTree where
  | leaf (entries : List TreeStep)
  | split (leftSize : Nat) (left right : StepTree)

def StepTree.entry : StepTree → Nat → TreeStep
  | .leaf entries, i => entries[i]?.getD ⟨none, 0, 0, 0, 0⟩
  | .split k left right, i => if i < k then left.entry i else right.entry (i - k)

def StepTree.checkedSize : StepTree → Option Nat
  | .leaf entries => some entries.length
  | .split k left right => do
    let l ← left.checkedSize
    let r ← right.checkedSize
    if l = k then some (l + r) else none

def StepTree.flatten : StepTree → List TreeStep
  | .leaf entries => entries
  | .split _ left right => left.flatten ++ right.flatten

theorem stepTree_lookup (tree : StepTree) (m : Nat) (valid : tree.checkedSize = some m) :
    tree.flatten.length = m ∧ ∀ i, tree.entry i = tree.flatten[i]?.getD ⟨none, 0, 0, 0, 0⟩ := by
  induction tree generalizing m with
  | leaf entries => exact ⟨Option.some.inj valid, fun _ => rfl⟩
  | split k l r hl hr =>
    cases lhs : l.checkedSize with
    | none => simp [StepTree.checkedSize, lhs] at valid
    | some nl =>
      cases rhs : r.checkedSize with
      | none => simp [StepTree.checkedSize, lhs, rhs] at valid
      | some nr =>
        by_cases eq : nl = k
        · have size : nl + nr = m := by simpa [StepTree.checkedSize, lhs, rhs, eq] using valid
          obtain ⟨llen, lget⟩ := hl nl lhs
          obtain ⟨rlen, rget⟩ := hr nr rhs
          refine ⟨by simpa [StepTree.flatten, llen, rlen] using size, ?_⟩
          intro i
          by_cases smaller : i < k
          · have bound : i < l.flatten.length := by simpa [llen, eq] using smaller
            simp [StepTree.entry, StepTree.flatten, smaller, List.getElem?_append_left bound, lget]
          · have bound : l.flatten.length ≤ i := by omega
            simp [StepTree.entry, StepTree.flatten, smaller, List.getElem?_append_right bound, llen, eq, rget]
        · simp [StepTree.checkedSize, lhs, rhs, eq] at valid

/-- Match a single-node ground observation `c * x[u] ≈ t` with `c ≠ 0`. -/
def groundCoeff (s : SparseRow) (u : Nat) : Option Int :=
  match s.terms with
  | [(i, c)] => if i = u ∧ c ≠ 0 then some c else none
  | _ => none

/-- Match a two-node opposite-sign edge `c * (x[u] - x[v]) ≈ t` with `u ≠ v` and `c ≠ 0`. -/
def edgeCoeff (s : SparseRow) (u v : Nat) : Option Int :=
  if u = v then none
  else
    match s.terms with
    | [(a, c1), (b, c2)] =>
      if a = u ∧ b = v ∧ c1 ≠ 0 ∧ c2 = -c1 then some c1
      else if a = v ∧ b = u ∧ c2 ≠ 0 ∧ c1 = -c2 then some c2
      else none
    | _ => none

theorem groundCoeff_response (n u : Nat) (hu : u < n) (s : SparseRow) (c : Int)
    (hg : groundCoeff s u = some c) (d : Nat → Int) :
    Energy.response (List.range n) s.toRow d = c * d u := by
  unfold groundCoeff at hg
  cases h : s.terms with
  | nil => simp [h] at hg
  | cons p ps =>
    cases ps with
    | nil =>
      obtain ⟨i, k⟩ := p
      simp only [h] at hg
      by_cases hc : i = u ∧ k ≠ 0
      · rw [if_pos hc, Option.some.injEq] at hg
        obtain ⟨rfl, hne⟩ := hc
        cases hg
        unfold Energy.response SparseRow.toRow sparseCoeff
        rw [h]
        have hterm : (fun j => total [(i, c)] (fun t => if t.1 = j then t.2 else 0) * d j) =
            (fun j => (if i = j then c else 0) * d j) := by
          funext j
          simp [total_cons, total_nil]
        rw [hterm]
        simpa [hu] using singleTerm_response n i c ⟨d, 1, by decide⟩
      · simp [hc] at hg
    | cons _ _ => simp [h] at hg

theorem edgeCoeff_response (n u v : Nat) (hu : u < n) (hv : v < n) (s : SparseRow) (c : Int)
    (he : edgeCoeff s u v = some c) (d : Nat → Int) :
    Energy.response (List.range n) s.toRow d = c * (d u - d v) := by
  unfold edgeCoeff at he
  by_cases huv : u = v
  · simp [huv] at he
  · simp only [if_neg huv] at he
    cases h : s.terms with
    | nil => simp [h] at he
    | cons p1 rest =>
      cases rest with
      | nil => simp [h] at he
      | cons p2 rest2 =>
        cases rest2 with
        | cons _ _ => simp [h] at he
        | nil =>
          obtain ⟨a, c1⟩ := p1
          obtain ⟨b, c2⟩ := p2
          simp only [h] at he
          by_cases h1 : a = u ∧ b = v ∧ c1 ≠ 0 ∧ c2 = -c1
          · rw [if_pos h1, Option.some.injEq] at he
            obtain ⟨rfl, rfl, hne1, rfl⟩ := h1
            cases he
            unfold Energy.response SparseRow.toRow sparseCoeff
            rw [h]
            have hterm : (fun i => total [(a, c), (b, -c)] (fun t => if t.1 = i then t.2 else 0) * d i) =
                (fun i => (if a = i then c else 0) * d i + (if b = i then -c else 0) * d i) := by
              funext i
              simp [total_cons, total_nil, Int.add_mul]
            rw [hterm, total_add]
            have hu' := singleTerm_response n a c ⟨d, 1, by decide⟩
            have hv' := singleTerm_response n b (-c) ⟨d, 1, by decide⟩
            dsimp only at hu' hv'
            rw [hu', hv', if_pos hu, if_pos hv, Int.neg_mul, Int.mul_sub]
            omega
          · by_cases h2 : a = v ∧ b = u ∧ c2 ≠ 0 ∧ c1 = -c2
            · rw [if_neg h1, if_pos h2, Option.some.injEq] at he
              obtain ⟨rfl, rfl, hne2, rfl⟩ := h2
              cases he
              unfold Energy.response SparseRow.toRow sparseCoeff
              rw [h]
              have hterm : (fun i => total [(a, -c), (b, c)] (fun t => if t.1 = i then t.2 else 0) * d i) =
                  (fun i => (if a = i then -c else 0) * d i + (if b = i then c else 0) * d i) := by
                funext i
                simp [total_cons, total_nil, Int.add_mul]
              rw [hterm, total_add]
              have hv' := singleTerm_response n a (-c) ⟨d, 1, by decide⟩
              have hu' := singleTerm_response n b c ⟨d, 1, by decide⟩
              dsimp only at hu' hv'
              rw [hu', hv', if_pos hu, if_pos hv, Int.neg_mul, Int.mul_sub]
              omega
            · simp [h1, h2] at he

def validStep (n rowCount rhoScale rhoMax : Nat) (rowTree : RowTree) (stepTree : StepTree)
    (free : Nat → Bool) (anchors x : QField) (u : Nat) : Bool :=
  let st := stepTree.entry u
  if free u then
    let row := rowTree.entry st.rowIdx
    decide (0 < st.depth ∧ st.rowIdx < rowCount ∧ st.cumRho ≤ rhoMax) &&
    match st.parent with
    | none =>
      match groundCoeff row u with
      | some c =>
        decide (st.depth = 1 ∧ st.cumRho = st.rho ∧
          (rhoScale : Int) ≤ (st.rho : Int) * ((row.weight : Int) * (c * c)))
      | none => false
    | some v =>
      let pv := stepTree.entry v
      match edgeCoeff row u v with
      | some c =>
        decide (v < n ∧ st.depth = pv.depth + 1 ∧ st.cumRho = pv.cumRho + st.rho ∧
          (rhoScale : Int) ≤ (st.rho : Int) * ((row.weight : Int) * (c * c)))
      | none => false
  else
    decide (st.depth = 0 ∧ st.cumRho = 0 ∧
      x.num u * (anchors.den : Int) = anchors.num u * (x.den : Int))

def checkOwnerSteps (n rowCount rhoScale rhoMax : Nat) (rowTree : RowTree) (stepTree : StepTree)
    (free : Nat → Bool) (anchors x : QField) (owner : List Nat) : Bool :=
  owner.all (validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x)

def ownerRhoSum (stepTree : StepTree) (free : Nat → Bool) (owner : List Nat) : Nat :=
  (owner.map fun i => if free i then (stepTree.entry i).cumRho else 0).sum

theorem ownerRhoSum_eq_total (stepTree : StepTree) (free : Nat → Bool) (o : List Nat) :
    (ownerRhoSum stepTree free o : Int) =
      total o (fun i => if free i then ((stepTree.entry i).cumRho : Int) else 0) := by
  unfold ownerRhoSum total
  induction o with
  | nil => simp
  | cons j js ih =>
    simp only [List.map_cons, List.sum_cons, Int.ofNat_add, ih]
    cases free j <;> simp

theorem sq_le_sq_right (u m : Int) (hm : 0 ≤ m) (h : u * u ≤ m * m) : u ≤ m := by
  by_cases le : u ≤ m
  · exact le
  · have h1 : m + 1 ≤ u := by omega
    have hpos : 0 ≤ m + 1 := by omega
    have sq : (m + 1) * (m + 1) ≤ u * u := Int.mul_le_mul h1 h1 hpos (by omega)
    have exp : (m + 1) * (m + 1) = m * m + m + m + 1 := by
      simp only [Int.add_mul, Int.mul_add]; omega
    omega

theorem sq_le_sq_natAbs (a b : Int) (hb : 0 ≤ b) (h : a * a ≤ b * b) : (a.natAbs : Int) ≤ b := by
  have habs : (a.natAbs : Int) * (a.natAbs : Int) = a * a := Int.natAbs_mul_self' a
  apply sq_le_sq_right (a.natAbs : Int) b hb
  omega

/-- Elementary integer Cauchy-Schwarz for two terms with nonnegative weights `A, B`. -/
theorem weighted_cauchy_two (a b A B X Y : Int)
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hX : 0 ≤ X) (hY : 0 ≤ Y)
    (ha : a * a ≤ A * X) (hb : b * b ≤ B * Y) :
    (a + b) * (a + b) ≤ (A + B) * (X + Y) := by
  have hAY : 0 ≤ A * Y := Int.mul_nonneg hA hY
  have hBX : 0 ≤ B * X := Int.mul_nonneg hB hX
  have hM : 0 ≤ A * Y + B * X := Int.add_nonneg hAY hBX
  have diffSq : 0 ≤ (A * Y - B * X) * (A * Y - B * X) := Energy.square_nonneg _
  have fourProd : 4 * ((A * Y) * (B * X)) ≤ (A * Y + B * X) * (A * Y + B * X) := by
    have hid : (A * Y + B * X) * (A * Y + B * X) - (A * Y - B * X) * (A * Y - B * X) =
        4 * ((A * Y) * (B * X)) := by
      have h4 : (4 : Int) = 2 + 2 := rfl
      rw [h4]
      simp only [Int.add_mul, Int.mul_add, Int.sub_mul, Int.mul_sub, Int.mul_comm (B * X) (A * Y)]
      omega
    omega
  have abSq : (2 * (a * b)) * (2 * (a * b)) = 4 * ((a * a) * (b * b)) := by ac_rfl
  have boundAB : 4 * ((a * a) * (b * b)) ≤ 4 * ((A * Y) * (B * X)) := by
    have p1 : (a * a) * (b * b) ≤ (A * X) * (B * Y) :=
      Int.mul_le_mul ha hb (Energy.square_nonneg b) (Int.mul_nonneg hA hX)
    have p2 : (A * X) * (B * Y) = (A * Y) * (B * X) := by ac_rfl
    omega
  have cross : 2 * (a * b) ≤ A * Y + B * X :=
    sq_le_sq_right (2 * (a * b)) (A * Y + B * X) hM (by omega)
  have expL : (a + b) * (a + b) = a * a + 2 * (a * b) + b * b := by
    simp only [Int.add_mul, Int.mul_add, Int.mul_comm b a]; omega
  have expR : (A + B) * (X + Y) = A * X + (A * Y + B * X) + B * Y := by
    simp only [Int.add_mul, Int.mul_add]; omega
  omega

theorem weighted_cauchy_two_scaled (K a b A B X Y : Int) (hK : 0 < K)
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hX : 0 ≤ X) (hY : 0 ≤ Y)
    (ha : K * (a * a) ≤ A * X) (hb : K * (b * b) ≤ B * Y) :
    K * ((a + b) * (a + b)) ≤ (A + B) * (X + Y) := by
  have hK0 : 0 ≤ K := Int.le_of_lt hK
  have w := weighted_cauchy_two (K * a) (K * b) (K * A) (K * B) X Y
    (Int.mul_nonneg hK0 hA) (Int.mul_nonneg hK0 hB) hX hY
    (by
      calc
        (K * a) * (K * a) = K * (K * (a * a)) := by ac_rfl
        _ ≤ K * (A * X) := Int.mul_le_mul_of_nonneg_left ha hK0
        _ = (K * A) * X := by ac_rfl)
    (by
      calc
        (K * b) * (K * b) = K * (K * (b * b)) := by ac_rfl
        _ ≤ K * (B * Y) := Int.mul_le_mul_of_nonneg_left hb hK0
        _ = (K * B) * Y := by ac_rfl)
  have lhsEq : (K * a + K * b) * (K * a + K * b) = K * (K * ((a + b) * (a + b))) := by
    simp only [← Int.mul_add]
    ac_rfl
  have rhsEq : (K * A + K * B) * (X + Y) = K * ((A + B) * (X + Y)) := by
    simp only [← Int.mul_add]
    ac_rfl
  rw [lhsEq, rhsEq] at w
  exact Int.le_of_mul_le_mul_left w hK

theorem total_nonneg (xs : List α) (f : α → Int) (hf : ∀ x ∈ xs, 0 ≤ f x) : 0 ≤ total xs f := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    simp only [total_cons]
    exact Int.add_nonneg (hf x (by simp)) (ih fun y hy => hf y (by simp [hy]))

theorem weighted_cauchy_sum (K : Int) (hK : 0 < K) (xs : List α) (d A E : α → Int)
    (hA : ∀ x ∈ xs, 0 ≤ A x) (hE : ∀ x ∈ xs, 0 ≤ E x)
    (hb : ∀ x ∈ xs, K * (d x * d x) ≤ A x * E x) :
    K * (total xs d * total xs d) ≤ total xs A * total xs E := by
  induction xs with
  | nil => simp
  | cons x rest ih =>
    have hA_tail := fun y hy => hA y (List.mem_cons_of_mem x hy)
    have hE_tail := fun y hy => hE y (List.mem_cons_of_mem x hy)
    have ih' := ih hA_tail hE_tail (fun y hy => hb y (List.mem_cons_of_mem x hy))
    simp only [total_cons]
    exact weighted_cauchy_two_scaled K (d x) (total rest d) (A x) (total rest A) (E x) (total rest E)
      hK (hA x (by simp)) (total_nonneg rest A hA_tail) (hE x (by simp)) (total_nonneg rest E hE_tail)
      (hb x (by simp)) ih'

theorem cauchy_schwarz (xs : List α) (f g : α → Int) :
    total xs (fun x => f x * g x) * total xs (fun x => f x * g x) ≤
      total xs (fun x => f x * f x) * total xs (fun x => g x * g x) := by
  simpa using weighted_cauchy_sum 1 (by decide) xs (fun x => f x * g x)
    (fun x => f x * f x) (fun x => g x * g x)
    (fun _ _ => Energy.square_nonneg _)
    (fun _ _ => Energy.square_nonneg _)
    (fun x _ => by
      simp only [Int.one_mul]
      have eq : (f x * g x) * (f x * g x) = (f x * f x) * (g x * g x) := by ac_rfl
      omega)

theorem cauchy_schwarz_ones (xs : List α) (f : α → Int) :
    total xs f * total xs f ≤ (xs.length : Int) * total xs (fun x => f x * f x) := by
  have h1 : total xs (fun _ => (1 : Int)) = (xs.length : Int) := by
    induction xs with
    | nil => simp
    | cons _ rest ih =>
      rw [total_cons, ih, List.length_cons, Int.ofNat_add]
      omega
  have cs := cauchy_schwarz xs (fun _ => 1) f
  simp only [Int.one_mul] at cs
  rw [h1] at cs
  exact cs

theorem curvature_eq_neg_residual_dot (p : Problem) (x y : QField)
    (hx : Feasible p x) (hy : Feasible p y) (hstat : Stationary p y) :
    Energy.curvature p.nodes p.rows (displacement x y) =
      total p.nodes fun i =>
        if p.free i then (-(y.den : Int) * normalEntry p x i) * displacement x y i else 0 := by
  have expand :
      Energy.curvature p.nodes p.rows (displacement x y) =
        (x.den : Int) * total p.rows (fun s =>
          (s.weight : Int) * (deviation p y s * Energy.response p.nodes s (displacement x y))) -
        (y.den : Int) * total p.rows (fun s =>
          (s.weight : Int) * (deviation p x s * Energy.response p.nodes s (displacement x y))) := by
    unfold Energy.curvature Energy.coupling
    rw [← total_scale, ← total_scale, ← total_sub]
    apply congrArg (total p.rows)
    funext s
    rw [response_displacement]
    simp only [Int.sub_mul, Int.mul_sub]
    ac_rfl
  have vanish : total p.rows (fun s =>
      (s.weight : Int) * (deviation p y s * Energy.response p.nodes s (displacement x y))) = 0 := by
    rw [weighted_normal_dot]
    apply total_zero_on
    intro i hi
    cases hf : p.free i with
    | false => simp [fixed_displacement_zero p x y hx hy i hi hf]
    | true => simp [hstat i hi hf]
  rw [expand, vanish, Int.mul_zero, Int.zero_sub, ← Int.neg_mul, weighted_normal_dot, ← total_scale]
  apply total_congr_on
  intro i hi
  cases hf : p.free i with
  | false => simp [fixed_displacement_zero p x y hx hy i hi hf]
  | true => simp [hf, Int.neg_mul]; ac_rfl

theorem step_rowIdx_injective (n rowCount rhoScale rhoMax : Nat) (rowTree : RowTree)
    (stepTree : StepTree) (free : Nat → Bool) (anchors x : QField)
    (u₁ u₂ : Nat) (hf₁ : free u₁ = true) (hf₂ : free u₂ = true)
    (hv₁ : validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x u₁ = true)
    (hv₂ : validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x u₂ = true)
    (sameIdx : (stepTree.entry u₁).rowIdx = (stepTree.entry u₂).rowIdx) :
    u₁ = u₂ := by
  simp only [validStep, hf₁, hf₂, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hv₁ hv₂
  rw [← sameIdx] at hv₂
  rcases hv₁ with ⟨⟨_, _, _⟩, p1⟩
  rcases hv₂ with ⟨⟨_, _, _⟩, p2⟩
  generalize rowTree.entry (stepTree.entry u₁).rowIdx = r at p1 p2
  cases hp1 : (stepTree.entry u₁).parent with
  | none =>
    cases hp2 : (stepTree.entry u₂).parent with
    | none =>
      simp only [hp1] at p1; simp only [hp2] at p2
      cases hg1 : groundCoeff r u₁ with
      | none => simp [hg1] at p1
      | some c1 =>
        cases hg2 : groundCoeff r u₂ with
        | none => simp [hg2] at p2
        | some c2 =>
          unfold groundCoeff at hg1 hg2
          cases hr : r.terms with
          | nil => simp [hr] at hg1
          | cons a rest =>
            cases rest with
            | nil =>
              simp only [hr] at hg1 hg2
              have ha1 : a.1 = u₁ := by
                by_cases h : a.1 = u₁ ∧ a.2 ≠ 0
                · exact h.1
                · simp [h] at hg1
              have ha2 : a.1 = u₂ := by
                by_cases h : a.1 = u₂ ∧ a.2 ≠ 0
                · exact h.1
                · simp [h] at hg2
              exact ha1.symm.trans ha2
            | cons _ _ => simp [hr] at hg1
    | some v2 =>
      simp only [hp1] at p1; simp only [hp2] at p2
      cases hg1 : groundCoeff r u₁ with
      | none => simp [hg1] at p1
      | some c1 =>
        cases he2 : edgeCoeff r u₂ v2 with
        | none => simp [he2] at p2
        | some c2 =>
          unfold groundCoeff at hg1; unfold edgeCoeff at he2
          by_cases huv2 : u₂ = v2
          · simp [huv2] at he2
          · simp only [if_neg huv2] at he2
            cases hr : r.terms with
            | nil => simp [hr] at hg1
            | cons _ rest =>
              cases rest with
              | nil => simp [hr] at he2
              | cons _ _ => simp [hr] at hg1
  | some v1 =>
    cases hp2 : (stepTree.entry u₂).parent with
    | none =>
      simp only [hp1] at p1; simp only [hp2] at p2
      cases he1 : edgeCoeff r u₁ v1 with
      | none => simp [he1] at p1
      | some c1 =>
        cases hg2 : groundCoeff r u₂ with
        | none => simp [hg2] at p2
        | some c2 =>
          unfold edgeCoeff at he1; unfold groundCoeff at hg2
          by_cases huv1 : u₁ = v1
          · simp [huv1] at he1
          · simp only [if_neg huv1] at he1
            cases hr : r.terms with
            | nil => simp [hr] at hg2
            | cons _ rest =>
              cases rest with
              | nil => simp [hr] at he1
              | cons _ _ => simp [hr] at hg2
    | some v2 =>
      simp only [hp1] at p1; simp only [hp2] at p2
      cases he1 : edgeCoeff r u₁ v1 with
      | none => simp [he1] at p1
      | some c1 =>
        cases he2 : edgeCoeff r u₂ v2 with
        | none => simp [he2] at p2
        | some c2 =>
          simp only [he1, decide_eq_true_eq] at p1
          simp only [he2, decide_eq_true_eq] at p2
          unfold edgeCoeff at he1 he2
          by_cases huv1 : u₁ = v1
          · simp [huv1] at he1
          · by_cases huv2 : u₂ = v2
            · simp [huv2] at he2
            · simp only [if_neg huv1] at he1
              simp only [if_neg huv2] at he2
              cases hr : r.terms with
              | nil => simp [hr] at he1
              | cons t1 rest1 =>
                cases rest1 with
                | nil => simp [hr] at he1
                | cons t2 rest2 =>
                  cases rest2 with
                  | cons _ _ => simp [hr] at he1
                  | nil =>
                    obtain ⟨a, k1⟩ := t1
                    obtain ⟨b, k2⟩ := t2
                    simp only [hr] at he1 he2
                    have mem1 : (u₁ = a ∧ v1 = b) ∨ (u₁ = b ∧ v1 = a) := by
                      by_cases ha : a = u₁ ∧ b = v1 ∧ k1 ≠ 0 ∧ k2 = -k1
                      · exact Or.inl ⟨ha.1.symm, ha.2.1.symm⟩
                      · by_cases hb : a = v1 ∧ b = u₁ ∧ k2 ≠ 0 ∧ k1 = -k2
                        · exact Or.inr ⟨hb.2.1.symm, hb.1.symm⟩
                        · simp [ha, hb] at he1
                    have mem2 : (u₂ = a ∧ v2 = b) ∨ (u₂ = b ∧ v2 = a) := by
                      by_cases ha : a = u₂ ∧ b = v2 ∧ k1 ≠ 0 ∧ k2 = -k1
                      · exact Or.inl ⟨ha.1.symm, ha.2.1.symm⟩
                      · by_cases hb : a = v2 ∧ b = u₂ ∧ k2 ≠ 0 ∧ k1 = -k2
                        · exact Or.inr ⟨hb.2.1.symm, hb.1.symm⟩
                        · simp [ha, hb] at he2
                    rcases mem1 with ⟨h1a, h1b⟩ | ⟨h1a, h1b⟩ <;>
                      rcases mem2 with ⟨h2a, h2b⟩ | ⟨h2a, h2b⟩
                    · exact h1a.trans h2a.symm
                    · have d1 : (stepTree.entry u₁).depth = (stepTree.entry u₂).depth + 1 := by
                        simpa [h1b, h2a] using p1.2.1
                      have d2 : (stepTree.entry u₂).depth = (stepTree.entry u₁).depth + 1 := by
                        simpa [h2b, h1a] using p2.2.1
                      omega
                    · have d1 : (stepTree.entry u₁).depth = (stepTree.entry u₂).depth + 1 := by
                        simpa [h1b, h2a] using p1.2.1
                      have d2 : (stepTree.entry u₂).depth = (stepTree.entry u₁).depth + 1 := by
                        simpa [h2b, h1a] using p2.2.1
                      omega
                    · exact h1a.trans h2a.symm

def forestPath (stepTree : StepTree) (free : Nat → Bool) : Nat → Nat → List Nat
  | 0, _ => []
  | d + 1, u =>
    if free u then
      match (stepTree.entry u).parent with
      | none => [u]
      | some v => u :: forestPath stepTree free d v
    else []

theorem total_erase (ys : List Nat) (a : Nat) (ha : a ∈ ys) (f : Nat → Int) :
    total ys f = f a + total (ys.erase a) f := by
  induction ys with
  | nil => simp at ha
  | cons y rest ih =>
    by_cases eq : y = a
    · subst eq
      simp [List.erase_cons_head]
    · have ne : (y == a) = false := beq_false_of_ne eq
      have mem : a ∈ rest := by
        rcases List.mem_cons.mp ha with h | h
        · exact absurd h.symm eq
        · exact h
      simp [List.erase_cons, ne, total_cons, ih mem]
      omega

theorem sum_nodup_subset_le (xs ys : List Nat) (f : Nat → Int)
    (nodup : xs.Nodup) (sub : ∀ a ∈ xs, a ∈ ys) (nonneg : ∀ a ∈ ys, 0 ≤ f a) :
    total xs f ≤ total ys f := by
  induction xs generalizing ys with
  | nil => exact total_nonneg ys f nonneg
  | cons a rest ih =>
    rw [List.nodup_cons] at nodup
    have ha : a ∈ ys := sub a (by simp)
    have subRest : ∀ b ∈ rest, b ∈ ys.erase a := by
      intro b hb
      have bne : b ≠ a := fun eq => nodup.1 (eq ▸ hb)
      exact (List.mem_erase_of_ne bne).mpr (sub b (by simp [hb]))
    have nnRest : ∀ b ∈ ys.erase a, 0 ≤ f b := fun b hb => nonneg b (List.mem_of_mem_erase hb)
    have h := ih (ys.erase a) nodup.2 subRest nnRest
    rw [total_erase ys a ha f, total_cons]
    omega

theorem forestPath_spec (n rowCount rhoScale rhoMax : Nat) (rows : List SparseRow)
    (rowTree : RowTree) (stepTree : StepTree) (free : Nat → Bool) (anchors x y : QField)
    (hx : Feasible (sparseProblem n rows free anchors) x)
    (hy : Feasible (sparseProblem n rows free anchors) y)
    (hRowSize : rowTree.checkedSize = some rowCount) (hRowFlat : rowTree.flatten = rows)
    (hAll : ∀ w < n, validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x w = true) :
    ∀ d u, u < n → free u = true → (stepTree.entry u).depth = d + 1 →
      let path := forestPath stepTree free (d + 1) u
      (∀ w ∈ path, w < n ∧ free w = true ∧ (stepTree.entry w).depth ≤ d + 1 ∧
        (stepTree.entry w).rowIdx < rowCount) ∧
      (path.map fun w => (stepTree.entry w).rowIdx).Nodup ∧
      total path (fun w => ((stepTree.entry w).rho : Int)) = ((stepTree.entry u).cumRho : Int) ∧
      total path (fun w =>
        match (stepTree.entry w).parent with
        | none => displacement x y w
        | some v => displacement x y w - displacement x y v) = displacement x y u ∧
      (∀ w ∈ path, (rhoScale : Int) * (
        (match (stepTree.entry w).parent with
         | none => displacement x y w
         | some v => displacement x y w - displacement x y v) *
        (match (stepTree.entry w).parent with
         | none => displacement x y w
         | some v => displacement x y w - displacement x y v)) ≤
        ((stepTree.entry w).rho : Int) *
          match rows[(stepTree.entry w).rowIdx]? with
          | none => 0
          | some s => (s.weight : Int) *
              (Energy.response (List.range n) s.toRow (displacement x y) *
               Energy.response (List.range n) s.toRow (displacement x y))) := by
  intro d
  induction d with
  | zero =>
    intro u hu hfu hdepth
    have hv := hAll u hu
    simp only [validStep, hfu, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hv
    rcases hv with ⟨⟨_, hri, _⟩, hp⟩
    obtain ⟨hlen, hget⟩ := rowTree_lookup rowTree rowCount hRowSize
    have hidxlt : (stepTree.entry u).rowIdx < rows.length := by
      rw [← hRowFlat, hlen]; exact hri
    have hrow : rowTree.entry (stepTree.entry u).rowIdx =
        rows[(stepTree.entry u).rowIdx]?.getD ⟨0, [], 0⟩ := by
      simpa [hRowFlat] using hget (stepTree.entry u).rowIdx
    cases hsome : rows[(stepTree.entry u).rowIdx]? with
    | none =>
      have : rows.length ≤ (stepTree.entry u).rowIdx := List.getElem?_eq_none_iff.mp hsome
      omega
    | some row =>
      have hroweq : rowTree.entry (stepTree.entry u).rowIdx = row := by rw [hrow, hsome]; rfl
      cases hpar : (stepTree.entry u).parent with
      | some v =>
        simp only [hpar] at hp
        cases he : edgeCoeff (rowTree.entry (stepTree.entry u).rowIdx) u v with
        | none => simp [he] at hp
        | some c =>
          simp only [he, decide_eq_true_eq] at hp
          have hfv : free v = false := by
            cases bv : free v
            · rfl
            · have hvv := hAll v hp.1
              simp only [validStep, bv, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hvv
              omega
          have hvv := hAll v hp.1
          simp only [validStep, hfv, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hvv
          have hpath : forestPath stepTree free 1 u = [u] := by
            simp [forestPath, hfu, hpar, hfv]
          rw [hpath]
          have hresp := edgeCoeff_response n u v hu hp.1 row c (by simpa [hroweq] using he) (displacement x y)
          have hdv : displacement x y v = 0 :=
            fixed_displacement_zero (sparseProblem n rows free anchors) x y hx hy v
              (List.mem_range.mpr hp.1) (by simpa [sparseProblem] using hfv)
          have hpBound : (rhoScale : Int) ≤ ((stepTree.entry u).rho : Int) * ((row.weight : Int) * (c * c)) := by
            simpa [hroweq] using hp.2.2.2
          refine ⟨by intro w hw; rcases (by simpa using hw : w = u) with rfl; exact ⟨hu, hfu, by omega, hri⟩,
            by simp, by simp [total_cons, total_nil, hp.2.2.1, hvv.2.1],
            by simp [total_cons, total_nil, hpar, hdv], ?_⟩
          intro w hw
          rcases (by simpa using hw : w = u) with rfl
          simp only [hpar, hsome, hresp]
          calc
            (rhoScale : Int) * ((displacement x y w - displacement x y v) * (displacement x y w - displacement x y v))
              = (displacement x y w - displacement x y v) * (displacement x y w - displacement x y v) * (rhoScale : Int) := by ac_rfl
            _ ≤ (displacement x y w - displacement x y v) * (displacement x y w - displacement x y v) *
                  (((stepTree.entry w).rho : Int) * ((row.weight : Int) * (c * c))) :=
                Int.mul_le_mul_of_nonneg_left hpBound
                  (Energy.square_nonneg (displacement x y w - displacement x y v))
            _ = ((stepTree.entry w).rho : Int) * ((row.weight : Int) *
                  ((c * (displacement x y w - displacement x y v)) *
                   (c * (displacement x y w - displacement x y v)))) := by ac_rfl
      | none =>
        simp only [hpar] at hp
        cases hg : groundCoeff (rowTree.entry (stepTree.entry u).rowIdx) u with
        | none => simp [hg] at hp
        | some c =>
          simp only [hg, decide_eq_true_eq] at hp
          have hpath : forestPath stepTree free 1 u = [u] := by simp [forestPath, hfu, hpar]
          rw [hpath]
          have hresp := groundCoeff_response n u hu row c (by simpa [hroweq] using hg) (displacement x y)
          have hpBound : (rhoScale : Int) ≤ ((stepTree.entry u).rho : Int) * ((row.weight : Int) * (c * c)) := by
            simpa [hroweq] using hp.2.2
          refine ⟨by intro w hw; rcases (by simpa using hw : w = u) with rfl; exact ⟨hu, hfu, by omega, hri⟩,
            by simp, by simp [total_cons, total_nil, hp.2.1],
            by simp [total_cons, total_nil, hpar], ?_⟩
          intro w hw
          rcases (by simpa using hw : w = u) with rfl
          simp only [hpar, hsome, hresp]
          calc
            (rhoScale : Int) * (displacement x y w * displacement x y w)
              = (displacement x y w * displacement x y w) * (rhoScale : Int) := by ac_rfl
            _ ≤ (displacement x y w * displacement x y w) *
                  (((stepTree.entry w).rho : Int) * ((row.weight : Int) * (c * c))) :=
                Int.mul_le_mul_of_nonneg_left hpBound
                  (Energy.square_nonneg (displacement x y w))
            _ = ((stepTree.entry w).rho : Int) * ((row.weight : Int) *
                  ((c * displacement x y w) * (c * displacement x y w))) := by ac_rfl
  | succ d ih =>
    intro u hu hfu hdepth
    have hv := hAll u hu
    simp only [validStep, hfu, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hv
    rcases hv with ⟨⟨_, hri, _⟩, hp⟩
    obtain ⟨hlen, hget⟩ := rowTree_lookup rowTree rowCount hRowSize
    have hidxlt : (stepTree.entry u).rowIdx < rows.length := by
      rw [← hRowFlat, hlen]; exact hri
    have hrow : rowTree.entry (stepTree.entry u).rowIdx =
        rows[(stepTree.entry u).rowIdx]?.getD ⟨0, [], 0⟩ := by
      simpa [hRowFlat] using hget (stepTree.entry u).rowIdx
    cases hsome : rows[(stepTree.entry u).rowIdx]? with
    | none =>
      have : rows.length ≤ (stepTree.entry u).rowIdx := List.getElem?_eq_none_iff.mp hsome
      omega
    | some row =>
      have hroweq : rowTree.entry (stepTree.entry u).rowIdx = row := by rw [hrow, hsome]; rfl
      cases hpar : (stepTree.entry u).parent with
      | none =>
        simp only [hpar] at hp
        cases hg : groundCoeff (rowTree.entry (stepTree.entry u).rowIdx) u with
        | none => simp [hg] at hp
        | some c =>
          simp only [hg, decide_eq_true_eq] at hp
          omega
      | some v =>
        simp only [hpar] at hp
        cases he : edgeCoeff (rowTree.entry (stepTree.entry u).rowIdx) u v with
        | none => simp [he] at hp
        | some c =>
          simp only [he, decide_eq_true_eq] at hp
          have hvlt : v < n := hp.1
          have hpv : (stepTree.entry v).depth = d + 1 := by omega
          have hvv := hAll v hvlt
          cases hfv : free v with
          | false =>
            simp only [validStep, hfv, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hvv
            omega
          | true =>
            obtain ⟨ihMem, ihNodup, ihRho, ihDisp, ihBound⟩ := ih v hvlt hfv hpv
            have hpath : forestPath stepTree free (d + 2) u = u :: forestPath stepTree free (d + 1) v := by
              simp [forestPath, hfu, hpar]
            rw [hpath]
            have hresp := edgeCoeff_response n u v hu hvlt row c (by simpa [hroweq] using he) (displacement x y)
            have hpBound : (rhoScale : Int) ≤ ((stepTree.entry u).rho : Int) * ((row.weight : Int) * (c * c)) := by
              simpa [hroweq] using hp.2.2.2
            have hu_not_mem : u ∉ forestPath stepTree free (d + 1) v := by
              intro hmem
              have hle := (ihMem u hmem).2.2.1
              omega
            have hu_idx_not_mem : (stepTree.entry u).rowIdx ∉
                (forestPath stepTree free (d + 1) v).map (fun w => (stepTree.entry w).rowIdx) := by
              intro hmem
              obtain ⟨w, hwmem, hweq⟩ := List.mem_map.mp hmem
              have hwinfo := ihMem w hwmem
              have heq := step_rowIdx_injective n rowCount rhoScale rhoMax rowTree stepTree free anchors x
                w u hwinfo.2.1 hfu (hAll w hwinfo.1) (hAll u hu) hweq
              subst heq
              exact hu_not_mem hwmem
            refine ⟨?_, ?_, ?_, ?_, ?_⟩
            · intro w hw
              rcases List.mem_cons.mp hw with eq | tail
              · subst eq; exact ⟨hu, hfu, by omega, hri⟩
              · have hwinfo := ihMem w tail
                exact ⟨hwinfo.1, hwinfo.2.1, by omega, hwinfo.2.2.2⟩
            · rw [List.map_cons, List.nodup_cons]
              exact ⟨hu_idx_not_mem, ihNodup⟩
            · rw [total_cons, ihRho]; omega
            · rw [total_cons, hpar, ihDisp]
              simp only [hpar]
              omega
            · intro w hw
              rcases List.mem_cons.mp hw with rfl | tail
              · simp only [hpar, hsome, hresp]
                calc
                  (rhoScale : Int) * ((displacement x y w - displacement x y v) * (displacement x y w - displacement x y v))
                    = (displacement x y w - displacement x y v) * (displacement x y w - displacement x y v) * (rhoScale : Int) := by ac_rfl
                  _ ≤ (displacement x y w - displacement x y v) * (displacement x y w - displacement x y v) *
                        (((stepTree.entry w).rho : Int) * ((row.weight : Int) * (c * c))) :=
                      Int.mul_le_mul_of_nonneg_left hpBound
                        (Energy.square_nonneg (displacement x y w - displacement x y v))
                  _ = ((stepTree.entry w).rho : Int) * ((row.weight : Int) *
                        ((c * (displacement x y w - displacement x y v)) *
                         (c * (displacement x y w - displacement x y v)))) := by ac_rfl
              · exact ihBound w tail

theorem curvature_eq_row_sum (n : Nat) (rows : List SparseRow) (d : Nat → Int) :
    Energy.curvature (List.range n) (rows.map SparseRow.toRow) d =
      total (List.range rows.length) fun idx =>
        match rows[idx]? with
        | none => 0
        | some s => (s.weight : Int) *
            (Energy.response (List.range n) s.toRow d *
             Energy.response (List.range n) s.toRow d) := by
  unfold Energy.curvature Energy.coupling
  induction rows with
  | nil => simp
  | cons r rs ih =>
    rw [List.length_cons, List.range_succ_eq_map, List.map_cons, total_cons]
    have hshift :
        total ((List.range rs.length).map Nat.succ) (fun idx =>
          match (r :: rs)[idx]? with
          | none => 0
          | some s => (s.weight : Int) *
              (Energy.response (List.range n) s.toRow d *
               Energy.response (List.range n) s.toRow d)) =
        total (List.range rs.length) (fun idx =>
          match rs[idx]? with
          | none => 0
          | some s => (s.weight : Int) *
              (Energy.response (List.range n) s.toRow d *
               Energy.response (List.range n) s.toRow d)) := by
      unfold total
      rw [List.map_map]
      rfl
    simp only [List.getElem?_cons_zero, total_cons, hshift]
    exact congrArg (_ + ·) ih

theorem path_displacement_bound (n rowCount rhoScale rhoMax : Nat) (rows : List SparseRow)
    (rowTree : RowTree) (stepTree : StepTree) (free : Nat → Bool) (anchors x x' y : QField)
    (hScale : 0 < rhoScale)
    (hRowSize : rowTree.checkedSize = some rowCount) (hRowFlat : rowTree.flatten = rows)
    (hx : Feasible (sparseProblem n rows free anchors) x)
    (hy : Feasible (sparseProblem n rows free anchors) y)
    (hAll : ∀ w < n, validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x' w = true)
    (hAnchorsEq : Feasible (sparseProblem n rows free anchors) x')
    (u : Nat) (hu : u < n) (hfu : free u = true) :
    (rhoScale : Int) * (displacement x y u * displacement x y u) ≤
      ((stepTree.entry u).cumRho : Int) *
        Energy.curvature (List.range n) (rows.map SparseRow.toRow) (displacement x y) := by
  have _hx' := hAnchorsEq
  have hFreeAll : ∀ w < n, free w = true →
      validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x w = true := by
    intro w hw hfw
    simpa [validStep, hfw] using hAll w hw
  have hFixAll : ∀ w < n, free w = false →
      validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x w = true := by
    intro w hw hfw
    have h0 := hAll w hw
    simp only [validStep, hfw, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at h0 ⊢
    exact ⟨h0.1, h0.2.1, by simpa [sparseProblem] using hx w (List.mem_range.mpr hw) hfw⟩
  have hXAll : ∀ w < n, validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x w = true := by
    intro w hw
    cases hfw : free w with
    | true => exact hFreeAll w hw hfw
    | false => exact hFixAll w hw hfw
  have hvu := hXAll u hu
  simp only [validStep, hfu, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hvu
  obtain ⟨d, hd⟩ : ∃ d, (stepTree.entry u).depth = d + 1 :=
    ⟨(stepTree.entry u).depth - 1, by omega⟩
  obtain ⟨hMem, hNodup, hRho, hDisp, hBound⟩ :=
    forestPath_spec n rowCount rhoScale rhoMax rows rowTree stepTree free anchors x y
      hx hy hRowSize hRowFlat hXAll d u hu hfu hd
  let path := forestPath stepTree free (d + 1) u
  let rowE : Nat → Int := fun idx =>
    match rows[idx]? with
    | none => 0
    | some s => (s.weight : Int) *
        (Energy.response (List.range n) s.toRow (displacement x y) *
         Energy.response (List.range n) s.toRow (displacement x y))
  have hCS := weighted_cauchy_sum (rhoScale : Int) (Int.ofNat_pos.mpr hScale) path
    (fun w => match (stepTree.entry w).parent with
      | none => displacement x y w
      | some v => displacement x y w - displacement x y v)
    (fun w => ((stepTree.entry w).rho : Int))
    (fun w => rowE (stepTree.entry w).rowIdx)
    (fun _ _ => Int.ofNat_zero_le _)
    (fun w _ => by
      dsimp only [rowE]
      cases rows[(stepTree.entry w).rowIdx]? with
      | none => exact Int.le_refl 0
      | some s => exact Int.mul_nonneg (Int.ofNat_zero_le _) (Energy.square_nonneg _))
    hBound
  rw [hDisp, hRho] at hCS
  have hlen : rows.length = rowCount := by
    rw [← hRowFlat]
    exact (rowTree_lookup rowTree rowCount hRowSize).1
  have hSub : total (path.map fun w => (stepTree.entry w).rowIdx) rowE ≤
      total (List.range rowCount) rowE := by
    apply sum_nodup_subset_le _ _ rowE hNodup
    · intro idx hidx
      obtain ⟨w, hw, rfl⟩ := List.mem_map.mp hidx
      exact List.mem_range.mpr (hMem w hw).2.2.2
    · intro idx _
      dsimp only [rowE]
      cases rows[idx]? with
      | none => exact Int.le_refl 0
      | some s => exact Int.mul_nonneg (Int.ofNat_zero_le _) (Energy.square_nonneg _)
  have hMapEq : total path (fun w => rowE (stepTree.entry w).rowIdx) =
      total (path.map fun w => (stepTree.entry w).rowIdx) rowE := by
    unfold total
    rw [List.map_map]
    rfl
  rw [hMapEq] at hCS
  have hCurv : total (List.range rowCount) rowE =
      Energy.curvature (List.range n) (rows.map SparseRow.toRow) (displacement x y) := by
    rw [← hlen, curvature_eq_row_sum]
  rw [hCurv] at hSub
  exact Int.le_trans hCS (Int.mul_le_mul_of_nonneg_left hSub (Int.ofNat_zero_le _))

theorem feasible_of_validSteps (n rowCount rhoScale rhoMax : Nat) (rows : List SparseRow)
    (rowTree : RowTree) (stepTree : StepTree) (free : Nat → Bool) (anchors x : QField)
    (hAll : ∀ w < n, validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x w = true) :
    Feasible (sparseProblem n rows free anchors) x := by
  intro i hi hfi
  have hiLt : i < n := List.mem_range.mp hi
  have hv := hAll i hiLt
  change free i = false at hfi
  simp only [validStep, hfi, Bool.false_eq_true, ↓reduceIte, decide_eq_true_eq] at hv
  exact hv.2.2

/-- Because every free node connects by positive-weight edges/roots to a hard anchor or soft
ground row, any two feasible stationary fields agree everywhere. -/
theorem stationary_unique (n rowCount rhoScale rhoMax : Nat) (rows : List SparseRow)
    (rowTree : RowTree) (stepTree : StepTree) (free : Nat → Bool) (anchors x : QField)
    (hScale : 0 < rhoScale)
    (hRowSize : rowTree.checkedSize = some rowCount) (hRowFlat : rowTree.flatten = rows)
    (hAll : ∀ w < n, validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x w = true)
    (y₁ y₂ : QField)
    (hy₁ : Feasible (sparseProblem n rows free anchors) y₁)
    (hs₁ : Stationary (sparseProblem n rows free anchors) y₁)
    (hy₂ : Feasible (sparseProblem n rows free anchors) y₂)
    (hs₂ : Stationary (sparseProblem n rows free anchors) y₂)
    (i : Nat) (hi : i ∈ (sparseProblem n rows free anchors).nodes) :
    (y₁.den : Int) * y₂.num i = (y₂.den : Int) * y₁.num i := by
  have hxF := feasible_of_validSteps n rowCount rhoScale rhoMax rows rowTree stepTree free anchors x hAll
  have hcurv : Energy.curvature (List.range n) (rows.map SparseRow.toRow) (displacement y₁ y₂) = 0 := by
    change Energy.curvature (sparseProblem n rows free anchors).nodes
      (sparseProblem n rows free anchors).rows (displacement y₁ y₂) = 0
    rw [curvature_eq_neg_residual_dot (sparseProblem n rows free anchors) y₁ y₂ hy₁ hy₂ hs₂]
    apply total_zero_on
    intro j hj
    cases hfj : (sparseProblem n rows free anchors).free j with
    | false => simp [hfj]
    | true => simp [hfj, hs₁ j hj hfj]
  cases hfi : free i with
  | false =>
    have hd := fixed_displacement_zero (sparseProblem n rows free anchors) y₁ y₂ hy₁ hy₂ i hi
      (by simpa [sparseProblem] using hfi)
    unfold displacement at hd
    omega
  | true =>
    have hiLt : i < n := List.mem_range.mp hi
    have hpb := path_displacement_bound n rowCount rhoScale rhoMax rows rowTree stepTree free
      anchors y₁ x y₂ hScale hRowSize hRowFlat hy₁ hy₂ hAll hxF i hiLt hfi
    rw [hcurv, Int.mul_zero] at hpb
    have hdz : displacement y₁ y₂ i = 0 := by
      by_cases hz : displacement y₁ y₂ i = 0
      · exact hz
      · have hpos : (0 : Int) < rhoScale := Int.ofNat_pos.mpr hScale
        have hsq : 0 < displacement y₁ y₂ i * displacement y₁ y₂ i := by
          by_cases hneg : 0 < displacement y₁ y₂ i
          · exact Int.mul_pos hneg hneg
          · exact Int.mul_pos_of_neg_of_neg (by omega) (by omega)
        have hmul := Int.mul_pos hpos hsq
        omega
    unfold displacement at hdz
    omega

/-- Global resistance-tree error enclosure: from per-node forest validity and global normal-equation
residual norm squared `resSq`, bound `|x - y|∞ ≤ limit` for every stationary feasible `y`. -/
theorem resistance_enclosure (n rowCount rhoScale rhoMax : Nat) (rows : List SparseRow)
    (rowTree : RowTree) (stepTree : StepTree) (free : Nat → Bool) (anchors x : QField)
    (limit : Budget) (rhoSum : Nat) (resSq : Int)
    (hScale : 0 < rhoScale)
    (hRowSize : rowTree.checkedSize = some rowCount) (hRowFlat : rowTree.flatten = rows)
    (hAll : ∀ w < n, validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x w = true)
    (hResEq : resSq = total (List.range n) (fun i =>
      if free i then
        let g := normalEntry (sparseProblem n rows free anchors) x i
        g * g
      else 0))
    (hRhoEq : (rhoSum : Int) = total (List.range n) (fun i =>
      if free i then ((stepTree.entry i).cumRho : Int) else 0))
    (hBudget : (rhoMax : Int) * (rhoSum : Int) * resSq * ((limit.den : Int) * limit.den) ≤
      ((rhoScale : Int) * rhoScale) * ((limit.num : Int) * limit.num) * ((x.den : Int) * x.den)) :
    ∀ y : QField, Feasible (sparseProblem n rows free anchors) y →
      Stationary (sparseProblem n rows free anchors) y →
      WithinFieldBudget (sparseProblem n rows free anchors) x y limit := by
  have hxF := feasible_of_validSteps n rowCount rhoScale rhoMax rows rowTree stepTree free anchors x hAll
  intro y hy hstat
  let p := sparseProblem n rows free anchors
  let d := displacement x y
  let E := Energy.curvature (List.range n) (rows.map SparseRow.toRow) d
  have hE_nn : 0 ≤ E := Energy.curvature_nonneg _ _ _
  have hCurvEq : E = total (List.range n) fun i =>
      (if free i then -(y.den : Int) * normalEntry p x i else 0) *
      (if free i then d i else 0) := by
    change Energy.curvature p.nodes p.rows (displacement x y) = _
    rw [curvature_eq_neg_residual_dot p x y hxF hy hstat]
    apply total_congr_on
    intro i _hi
    cases hfi : free i <;> simp [hfi, p, sparseProblem, d]
  have hCS := cauchy_schwarz (List.range n)
    (fun i => if free i then -(y.den : Int) * normalEntry p x i else 0)
    (fun i => if free i then d i else 0)
  rw [← hCurvEq] at hCS
  have hR_sum :
      total (List.range n) (fun i =>
        (if free i then -(y.den : Int) * normalEntry p x i else 0) *
        (if free i then -(y.den : Int) * normalEntry p x i else 0)) =
      ((y.den : Int) * y.den) * resSq := by
    rw [hResEq, ← total_scale]
    apply total_congr_on
    intro i _hi
    cases hfi : free i
    · simp [hfi]
    · simp only [hfi, ↓reduceIte, p, Int.neg_mul, Int.mul_neg, Int.neg_neg]
      ac_rfl
  have hD_sum :
      (rhoScale : Int) * total (List.range n) (fun i =>
        (if free i then d i else 0) * (if free i then d i else 0)) ≤
      (rhoSum : Int) * E := by
    rw [← total_scale, hRhoEq, ← total_scale_right]
    apply ResidualAccuracy.total_mono
    intro i hi
    have hiLt : i < n := List.mem_range.mp hi
    cases hfi : free i
    · simp [hfi]
    · simp only [hfi, ↓reduceIte]
      exact path_displacement_bound n rowCount rhoScale rhoMax rows rowTree stepTree free
        anchors x x y hScale hRowSize hRowFlat hxF hy hAll hxF i hiLt hfi
  have hScalePos : (0 : Int) < rhoScale := Int.ofNat_pos.mpr hScale
  have hrs : 0 ≤ resSq := by
    rw [hResEq]
    apply total_nonneg
    intro i _; cases free i
    · exact Int.le_refl 0
    · exact Energy.square_nonneg _
  have hy2 : 0 ≤ (y.den : Int) * y.den := Int.mul_nonneg (Int.ofNat_zero_le _) (Int.ofNat_zero_le _)
  have hScaleE : (rhoScale : Int) * E ≤ ((y.den : Int) * y.den) * resSq * (rhoSum : Int) := by
    by_cases hEz : E = 0
    · rw [hEz, Int.mul_zero]
      exact Int.mul_nonneg (Int.mul_nonneg hy2 hrs) (Int.ofNat_zero_le _)
    · have hEpos : 0 < E := by omega
      have hMul : (rhoScale : Int) * (E * E) ≤
          ((y.den : Int) * y.den * resSq) * ((rhoSum : Int) * E) := by
        calc
          (rhoScale : Int) * (E * E)
            ≤ (rhoScale : Int) * (((y.den : Int) * y.den * resSq) *
                total (List.range n) (fun i => (if free i then d i else 0) * (if free i then d i else 0))) := by
              rw [← hR_sum]
              exact Int.mul_le_mul_of_nonneg_left hCS (Int.le_of_lt hScalePos)
          _ = ((y.den : Int) * y.den * resSq) * ((rhoScale : Int) *
                total (List.range n) (fun i => (if free i then d i else 0) * (if free i then d i else 0))) := by
              ac_rfl
          _ ≤ ((y.den : Int) * y.den * resSq) * ((rhoSum : Int) * E) := by
              exact Int.mul_le_mul_of_nonneg_left hD_sum (Int.mul_nonneg hy2 hrs)
      have hRearr : E * ((rhoScale : Int) * E) ≤ E * (((y.den : Int) * y.den) * resSq * (rhoSum : Int)) := by
        simpa only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using hMul
      exact Int.le_of_mul_le_mul_left hRearr hEpos
  intro i hi
  cases hfi : free i with
  | false =>
    have hdz := fixed_displacement_zero p x y hxF hy i hi (by simpa [p, sparseProblem] using hfi)
    rw [hdz]
    simp only [Int.natAbs_zero, Nat.zero_mul, Nat.zero_le]
  | true =>
    have hiLt : i < n := List.mem_range.mp hi
    have hvu := hAll i hiLt
    simp only [validStep, hfi, ↓reduceIte, Bool.and_eq_true, decide_eq_true_eq] at hvu
    have hCum : ((stepTree.entry i).cumRho : Int) ≤ (rhoMax : Int) := Int.ofNat_le.mpr hvu.1.2.2
    have hPath := path_displacement_bound n rowCount rhoScale rhoMax rows rowTree stepTree free
      anchors x x y hScale hRowSize hRowFlat hxF hy hAll hxF i hiLt hfi
    have hd2 : ((rhoScale : Int) * rhoScale) * (d i * d i) ≤
        ((rhoMax : Int) * (rhoSum : Int) * resSq) * ((y.den : Int) * y.den) := by
      calc
        ((rhoScale : Int) * rhoScale) * (d i * d i)
          = (rhoScale : Int) * ((rhoScale : Int) * (d i * d i)) := by ac_rfl
        _ ≤ (rhoScale : Int) * (((stepTree.entry i).cumRho : Int) * E) :=
            Int.mul_le_mul_of_nonneg_left hPath (Int.le_of_lt hScalePos)
        _ = ((stepTree.entry i).cumRho : Int) * ((rhoScale : Int) * E) := by ac_rfl
        _ ≤ (rhoMax : Int) * ((rhoScale : Int) * E) :=
            Int.mul_le_mul_of_nonneg_right hCum (Int.mul_nonneg (Int.le_of_lt hScalePos) hE_nn)
        _ ≤ (rhoMax : Int) * (((y.den : Int) * y.den) * resSq * (rhoSum : Int)) :=
            Int.mul_le_mul_of_nonneg_left hScaleE (Int.ofNat_zero_le _)
        _ = ((rhoMax : Int) * (rhoSum : Int) * resSq) * ((y.den : Int) * y.den) := by ac_rfl
    have hlimDen2 : 0 ≤ (limit.den : Int) * limit.den :=
      Int.mul_nonneg (Int.ofNat_zero_le _) (Int.ofNat_zero_le _)
    have hScale2 : (0 : Int) < (rhoScale : Int) * rhoScale := Int.mul_pos hScalePos hScalePos
    have hCleared : ((rhoScale : Int) * rhoScale) *
          ((d i * (limit.den : Int)) * (d i * (limit.den : Int))) ≤
        ((rhoScale : Int) * rhoScale) *
          (((limit.num : Int) * x.den * y.den) * ((limit.num : Int) * x.den * y.den)) := by
      calc
        ((rhoScale : Int) * rhoScale) * ((d i * (limit.den : Int)) * (d i * (limit.den : Int)))
          = (((rhoScale : Int) * rhoScale) * (d i * d i)) * ((limit.den : Int) * limit.den) := by ac_rfl
        _ ≤ (((rhoMax : Int) * (rhoSum : Int) * resSq) * ((y.den : Int) * y.den)) *
              ((limit.den : Int) * limit.den) := Int.mul_le_mul_of_nonneg_right hd2 hlimDen2
        _ = ((rhoMax : Int) * (rhoSum : Int) * resSq * ((limit.den : Int) * limit.den)) *
              ((y.den : Int) * y.den) := by ac_rfl
        _ ≤ (((rhoScale : Int) * rhoScale) * ((limit.num : Int) * limit.num) * ((x.den : Int) * x.den)) *
              ((y.den : Int) * y.den) :=
            Int.mul_le_mul_of_nonneg_right hBudget hy2
        _ = ((rhoScale : Int) * rhoScale) *
              (((limit.num : Int) * x.den * y.den) * ((limit.num : Int) * x.den * y.den)) := by ac_rfl
    have hSq : (d i * (limit.den : Int)) * (d i * (limit.den : Int)) ≤
        ((limit.num : Int) * x.den * y.den) * ((limit.num : Int) * x.den * y.den) :=
      Int.le_of_mul_le_mul_left hCleared hScale2
    have hBoundPos : 0 ≤ (limit.num : Int) * x.den * y.den :=
      Int.mul_nonneg (Int.mul_nonneg (Int.ofNat_zero_le _) (Int.ofNat_zero_le _)) (Int.ofNat_zero_le _)
    have hAbs := sq_le_sq_natAbs (d i * (limit.den : Int)) ((limit.num : Int) * x.den * y.den) hBoundPos hSq
    rw [Int.natAbs_mul, Int.natAbs_ofNat] at hAbs
    exact Int.ofNat_le.mp hAbs

/-- Composed per-owner certificate soundness: consumes partitioned `ownerSpecs`, compiles
independent owner `.olean` verdicts `(checkOwnerSteps ∧ ownerResidualSq = expRes ∧ ownerRhoSum = expRho)`,
and certifies feasibility, stationary uniqueness, and uniform `L∞` proximity `WithinFieldBudget`. -/
theorem checkResistanceOwners_sound (n rowCount rhoScale rhoMax : Nat) (rows : List SparseRow)
    (rowTree : RowTree) (stepTree : StepTree) (free : Nat → Bool) (anchors x : QField)
    (limit : Budget) (ownerSpecs : List (List Nat × Int × Nat))
    (hScale : 0 < rhoScale)
    (hRowSize : rowTree.checkedSize = some rowCount) (hRowFlat : rowTree.flatten = rows)
    (closed : (rows.all fun r => r.terms.all fun t => decide (t.1 < n)) = true)
    (coverage : (ownerSpecs.map (·.1)).flatten = List.range n)
    (checked : (ownerSpecs.all fun spec =>
      checkOwnerSteps n rowCount rhoScale rhoMax rowTree stepTree free anchors x spec.1 &&
      decide (ownerResidualSq rows free x spec.1 = spec.2.1) &&
      decide (ownerRhoSum stepTree free spec.1 = spec.2.2)) = true)
    (hBudget : (rhoMax : Int) *
        (total ownerSpecs fun s => (s.2.2 : Int)) *
        (total ownerSpecs fun s => s.2.1) * ((limit.den : Int) * limit.den) ≤
      ((rhoScale : Int) * rhoScale) * ((limit.num : Int) * limit.num) * ((x.den : Int) * x.den)) :
    Feasible (sparseProblem n rows free anchors) x ∧
    (∀ y₁ y₂ : QField, Feasible (sparseProblem n rows free anchors) y₁ →
      Stationary (sparseProblem n rows free anchors) y₁ →
      Feasible (sparseProblem n rows free anchors) y₂ →
      Stationary (sparseProblem n rows free anchors) y₂ →
      ∀ i ∈ (sparseProblem n rows free anchors).nodes,
        (y₁.den : Int) * y₂.num i = (y₂.den : Int) * y₁.num i) ∧
    (∀ y : QField, Feasible (sparseProblem n rows free anchors) y →
      Stationary (sparseProblem n rows free anchors) y →
      WithinFieldBudget (sparseProblem n rows free anchors) x y limit) := by
  have hSpecAll := List.all_eq_true.mp checked
  have hAll : ∀ w < n, validStep n rowCount rhoScale rhoMax rowTree stepTree free anchors x w = true := by
    intro w hw
    have hmem : w ∈ (ownerSpecs.map (·.1)).flatten := coverage ▸ List.mem_range.mpr hw
    obtain ⟨o, ho, hwo⟩ := List.mem_flatten.mp hmem
    obtain ⟨spec, hspec, rfl⟩ := List.mem_map.mp ho
    have ok := hSpecAll spec hspec
    simp only [Bool.and_eq_true] at ok
    exact List.all_eq_true.mp ok.1.1 w hwo
  have hResEq : total ownerSpecs (fun s => s.2.1) =
      total (List.range n) (fun i =>
        if free i then
          let g := normalEntry (sparseProblem n rows free anchors) x i
          g * g
        else 0) := by
    have h1 : total ownerSpecs (fun s => s.2.1) =
        total (ownerSpecs.map (·.1)) (ownerResidualSq rows free x) := by
      unfold total
      rw [List.map_map]
      apply congrArg List.sum
      apply List.map_congr_left
      intro spec hspec
      have ok := hSpecAll spec hspec
      simp only [Bool.and_eq_true, decide_eq_true_eq] at ok
      exact ok.1.2.symm
    rw [h1]
    exact ownersResidualSq_global n rows free anchors x (ownerSpecs.map (·.1)) closed
      (coverage ▸ List.Perm.refl _)
  have hRhoEq : total ownerSpecs (fun s => (s.2.2 : Int)) =
      total (List.range n) (fun i => if free i then ((stepTree.entry i).cumRho : Int) else 0) := by
    have h1 : total ownerSpecs (fun s => (s.2.2 : Int)) =
        total (ownerSpecs.map (·.1)) (fun o => (ownerRhoSum stepTree free o : Int)) := by
      unfold total
      rw [List.map_map]
      apply congrArg List.sum
      apply List.map_congr_left
      intro spec hspec
      have ok := hSpecAll spec hspec
      simp only [Bool.and_eq_true, decide_eq_true_eq] at ok
      exact congrArg Int.ofNat ok.2.symm
    have h2 : total (ownerSpecs.map (·.1)) (fun o => (ownerRhoSum stepTree free o : Int)) =
        total (ownerSpecs.map (·.1)) (fun o => total o (fun i =>
          if free i then ((stepTree.entry i).cumRho : Int) else 0)) := by
      apply total_congr_on
      intro o _ho
      exact ownerRhoSum_eq_total stepTree free o
    rw [h1, h2, total_flatten, coverage]
  have hRhoNatEq : total ownerSpecs (fun s => (s.2.2 : Int)) =
      ((total ownerSpecs (fun s => (s.2.2 : Int))).toNat : Int) := by
    have hnn : 0 ≤ total ownerSpecs (fun s => (s.2.2 : Int)) :=
      total_nonneg _ _ (fun _ _ => Int.ofNat_zero_le _)
    omega
  refine ⟨feasible_of_validSteps n rowCount rhoScale rhoMax rows rowTree stepTree free anchors x hAll,
    stationary_unique n rowCount rhoScale rhoMax rows rowTree stepTree free anchors x hScale hRowSize hRowFlat hAll,
    resistance_enclosure n rowCount rhoScale rhoMax rows rowTree stepTree free anchors x limit
      (total ownerSpecs (fun s => (s.2.2 : Int))).toNat (total ownerSpecs (fun s => s.2.1))
      hScale hRowSize hRowFlat hAll hResEq (by rw [← hRhoNatEq, hRhoEq]) (by rw [← hRhoNatEq]; exact hBudget)⟩

end WindingPilot.Resistance
