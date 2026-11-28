import WindingPilot.Optimality

namespace WindingPilot.DualBound

open WindingPilot.Optimality
open WindingPilot.Energy (Row)
open WindingPilot.Galerkin (total total_scale total_add)

/-- Rational residual-like values z_s, one per observation row, with a common
positive denominator independent of all field denominators. The physical flux
is weight_s * z_s. Fixed nodes may carry a nonzero reaction. -/
structure Witness where
  num : Row → Int
  den : Nat
  pos : 0 < den

def Equilibrated (p : Problem) (z : Witness) : Prop :=
  ∀ i ∈ p.nodes, p.free i = true → Energy.transposeRows p.rows z.num i = 0

def checkEquilibrium (p : Problem) (z : Witness) : Bool :=
  p.nodes.all fun i => !p.free i || Energy.transposeRows p.rows z.num i == 0

theorem checkEquilibrium_iff (p : Problem) (z : Witness) :
    checkEquilibrium p z = true ↔ Equilibrated p z := by
  constructor
  · intro h i hi hf
    have hnode := List.all_eq_true.mp h i hi
    simpa [hf] using hnode
  · intro h
    apply List.all_eq_true.mpr
    intro i hi
    cases hfree : p.free i with
    | false => simp [hfree]
    | true => simp [hfree, h i hi hfree]

def weightedSquare (rows : List Row) (f : Row → Int) : Int :=
  total rows fun s => (s.weight : Int) * (f s * f s)

theorem weightedSquare_nonneg (rows : List Row) (f : Row → Int) :
    0 ≤ weightedSquare rows f := by
  induction rows with
  | nil => simp [weightedSquare]
  | cons s ss ih =>
    change 0 ≤ (s.weight : Int) * (f s * f s) + weightedSquare ss f
    exact Int.add_nonneg (Int.mul_nonneg (Int.ofNat_zero_le _) (Energy.square_nonneg _)) ih

/-- Divide by (x.den * z.den)^2 to get the computable squared residual/flux mismatch. -/
def errorNumerator (p : Problem) (x : QField) (z : Witness) : Int :=
  weightedSquare p.rows fun s => (z.den : Int) * deviation p x s - (x.den : Int) * z.num s

def pairing (p : Problem) (x : QField) (z : Witness) : Int :=
  total p.rows fun s => (s.weight : Int) * (z.num s * deviation p x s)

/-- Divide by x.den * z.den^2. Equilibrium makes the result the same for
every feasible reference x, including the supplied anchor field itself. -/
def dualNumerator (p : Problem) (x : QField) (z : Witness) : Int :=
  (2 * (z.den : Int)) * pairing p x z - (x.den : Int) * weightedSquare p.rows z.num

theorem pairing_invariant (p : Problem) (x y : QField) (z : Witness)
    (hx : Feasible p x) (hy : Feasible p y) (hz : Equilibrated p z) :
    (x.den : Int) * pairing p y z = (y.den : Int) * pairing p x z := by
  have zero : total p.rows (fun s => (s.weight : Int) *
      (z.num s * Energy.response p.nodes s (displacement x y))) = 0 := by
    rw [← Energy.dot_transposeRows]
    apply Consensus.total_zero_on
    intro i hi
    cases hf : p.free i with
    | false => simp [fixed_displacement_zero p x y hx hy i hi hf]
    | true => simp [hz i hi hf]
  have diff : total p.rows (fun s => (s.weight : Int) *
      (z.num s * Energy.response p.nodes s (displacement x y))) =
      (x.den : Int) * pairing p y z - (y.den : Int) * pairing p x z := by
    unfold pairing
    rw [← total_scale, ← total_scale, ← Consensus.total_sub]
    apply congrArg (total p.rows)
    funext s
    rw [response_displacement]
    simp only [Int.mul_sub]
    ac_rfl
  omega

theorem dual_invariant (p : Problem) (x y : QField) (z : Witness)
    (hx : Feasible p x) (hy : Feasible p y) (hz : Equilibrated p z) :
    (x.den : Int) * dualNumerator p y z = (y.den : Int) * dualNumerator p x z := by
  have hp := pairing_invariant p x y z hx hy hz
  simp only [dualNumerator, Int.mul_sub]
  rw [Int.mul_left_comm _ (2 * (z.den : Int)) (pairing p y z), hp]
  ac_rfl

theorem square_row (w u v k a : Int) :
    (k*k)*(w*(u*u)) = w*((k*u-a*v)*(k*u-a*v)) +
      (a*(2*k))*(w*(v*u)) - (a*a)*(w*(v*v)) := by
  rw [show 2*k = k+k by omega]
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg,
    Int.neg_neg, Int.neg_add, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  omega

/-- Completion of squares, with no assumption on the candidate or witness. -/
theorem exact_gap (p : Problem) (x : QField) (z : Witness) :
    ((z.den : Int)*z.den) * objectiveNumerator p x = errorNumerator p x z +
      (x.den : Int) * dualNumerator p x z := by
  unfold objectiveNumerator errorNumerator dualNumerator pairing weightedSquare
  rw [Int.mul_sub, ← Int.mul_assoc (x.den : Int) (2 * (z.den : Int)),
    ← Int.mul_assoc (x.den : Int) (x.den : Int), ← Int.add_sub_assoc]
  rw [← total_scale, ← total_scale, ← total_scale, ← total_add, ← Consensus.total_sub]
  apply congrArg (total p.rows)
  funext s
  exact square_row s.weight (deviation p x s) (z.num s) z.den x.den

theorem dual_lower_bound (p : Problem) (reference y : QField) (z : Witness)
    (href : Feasible p reference) (hy : Feasible p y) (hz : Equilibrated p z) :
    ((y.den : Int)*y.den) * dualNumerator p reference z ≤
      (reference.den : Int) * (((z.den : Int)*z.den) * objectiveNumerator p y) := by
  rw [exact_gap, Int.mul_add, Int.mul_left_comm (reference.den : Int) (y.den : Int),
    dual_invariant p reference y z href hy hz, Int.mul_assoc]
  have hn := Int.mul_nonneg (Int.ofNat_zero_le reference.den)
    (weightedSquare_nonneg p.rows (fun s => (z.den : Int) * deviation p y s - (y.den : Int) * z.num s))
  change 0 ≤ (reference.den : Int) * errorNumerator p y z at hn
  omega

/-- For every feasible rational comparison y, E(x)-E(y) ≤ the computable
errorNumerator(x,z)/(x.den*z.den)^2. In particular y may be any minimizer.
No positive definiteness, uniqueness, known minimizer, or estimate of a
spectral gap is required. All denominators are positive by construction. -/
theorem upper_bound (p : Problem) (x y : QField) (z : Witness)
    (hx : Feasible p x) (hy : Feasible p y) (hz : Equilibrated p z) :
    ((y.den : Int)*y.den) * (((z.den : Int)*z.den) * objectiveNumerator p x -
        errorNumerator p x z) ≤
      ((x.den : Int)*x.den) * (((z.den : Int)*z.den) * objectiveNumerator p y) := by
  have h := Int.mul_le_mul_of_nonneg_left (dual_lower_bound p x y z hx hy hz)
    (Int.ofNat_zero_le x.den)
  rw [exact_gap p x z, show errorNumerator p x z + (x.den : Int) * dualNumerator p x z -
      errorNumerator p x z = (x.den : Int) * dualNumerator p x z by omega]
  simpa only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using h

def checkFeasible (p : Problem) (x : QField) : Bool :=
  p.nodes.all fun i => p.free i ||
    (x.num i * (p.anchors.den : Int) == p.anchors.num i * (x.den : Int))

theorem checkFeasible_iff (p : Problem) (x : QField) :
    checkFeasible p x = true ↔ Feasible p x := by
  constructor
  · intro h i hi hf
    have hnode := List.all_eq_true.mp h i hi
    simpa [hf] using hnode
  · intro h
    apply List.all_eq_true.mpr
    intro i hi
    cases hf : p.free i with
    | false => simp [hf, h i hi hf]
    | true => simp [hf]

/-- Nonnegative allowed absolute objective gap, with a strictly positive denominator. -/
structure Budget where
  num : Nat
  den : Nat
  pos : 0 < den

/-- All inputs to this finite certificate are the independent problem, the saved
candidate, the row witness and the budget. No comparison field is an input. -/
def accepts (p : Problem) (x : QField) (z : Witness) (budget : Budget) : Bool :=
  checkFeasible p x && checkEquilibrium p z &&
    decide ((budget.den : Int) * errorNumerator p x z ≤
      (budget.num : Int) * (((x.den : Int)*x.den) * ((z.den : Int)*z.den)))

theorem clear_budget (a b k X Y g e d : Int) (hk : 0 < k) (hb : 0 ≤ b) (hd : 0 ≤ d)
    (hgap : b*(k*X - g) ≤ a*(k*Y)) (hbudget : d*g ≤ e*(a*k)) :
    d*(b*X-a*Y) ≤ e*(a*b) := by
  have mid : k*(b*X-a*Y) ≤ b*g := by
    rw [Int.mul_sub] at hgap ⊢
    rw [Int.mul_left_comm b k, Int.mul_left_comm a k] at hgap
    omega
  have combined := Int.le_trans (Int.mul_le_mul_of_nonneg_left mid hd) (by
    calc
      d*(b*g) = b*(d*g) := by ac_rfl
      _ ≤ b*(e*(a*k)) := Int.mul_le_mul_of_nonneg_left hbudget hb)
  apply Int.le_of_mul_le_mul_left (a := k) _ hk
  calc
    k*(d*(b*X-a*Y)) = d*(k*(b*X-a*Y)) := by ac_rfl
    _ ≤ b*(e*(a*k)) := combined
    _ = k*(e*(a*b)) := by ac_rfl

/-- If the computable check returns true, the field satisfies the prescribed
anchors and E(x) - E(y) ≤ budget for every feasible rational field y of any
denominator. The objective is the weighted sum of squares, with no factor 1/2. -/
theorem accepts_sound (p : Problem) (x : QField) (z : Witness) (budget : Budget)
    (h : accepts p x z budget = true) :
    Feasible p x ∧ ∀ y : QField, Feasible p y →
      (budget.den : Int) * (((y.den : Int) * y.den) * objectiveNumerator p x -
        ((x.den : Int) * x.den) * objectiveNumerator p y) ≤
        (budget.num : Int) * (((x.den : Int) * x.den) * ((y.den : Int) * y.den)) := by
  simp only [accepts, Bool.and_eq_true, decide_eq_true_eq] at h
  have hx := (checkFeasible_iff p x).mp h.1.1
  have hz := (checkEquilibrium_iff p z).mp h.1.2
  refine ⟨hx, fun y hy => ?_⟩
  exact clear_budget _ _ _ _ _ _ _ _
    (Int.mul_pos (Int.ofNat_pos.mpr z.pos) (Int.ofNat_pos.mpr z.pos))
    (Energy.square_nonneg _) (Int.ofNat_zero_le budget.den) (upper_bound p x y z hx hy hz) h.2

/-- Check the supplied finite problem against the independent shape of a dense ZYX field.
The canonical flattened domain covers each voxel once. Observations and gauges are
supplied by the mathematical specification, independently of the solving algorithm. -/
def acceptsVolume (nz ny nx : Nat) (p : Problem) (x : QField) (z : Witness) (budget : Budget) : Bool :=
  coversVolume nz ny nx p && accepts p x z budget

theorem acceptsVolume_sound (nz ny nx : Nat) (p : Problem) (x : QField) (z : Witness) (budget : Budget)
    (h : acceptsVolume nz ny nx p x z budget = true) :
    0 < nz*ny*nx ∧ p.nodes = List.range (nz*ny*nx) ∧ Feasible p x ∧
      ∀ y : QField, Feasible p y →
        (budget.den : Int) * (((y.den : Int) * y.den) * objectiveNumerator p x -
          ((x.den : Int) * x.den) * objectiveNumerator p y) ≤
          (budget.num : Int) * (((x.den : Int) * x.den) * ((y.den : Int) * y.den)) := by
  simp only [acceptsVolume, coversVolume, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.1, h.1.2, accepts_sound p x z budget h.2⟩

/-- Bound the distance between two rational fields without rounding either one. -/
def WithinFieldBudget (p : Problem) (x y : QField) (limit : Budget) : Prop :=
  ∀ i ∈ p.nodes,
    (displacement x y i).natAbs * limit.den ≤ limit.num * x.den * y.den

def checkFieldBudget (nz ny nx : Nat) (p : Problem) (x y : QField) (limit : Budget) : Bool :=
  coversVolume nz ny nx p && checkFeasible p x && check p y &&
    p.nodes.all (fun i => decide
      ((displacement x y i).natAbs * limit.den ≤ limit.num * x.den * y.den))

/-- Certify proximity to an exact minimizer checked against the original observations. -/
theorem checkFieldBudget_sound (nz ny nx : Nat) (p : Problem) (x y : QField) (limit : Budget)
    (h : checkFieldBudget nz ny nx p x y limit = true) :
    0 < nz*ny*nx ∧ p.nodes = List.range (nz*ny*nx) ∧ Feasible p x ∧ Feasible p y ∧
    (∀ z : QField, Feasible p z →
      ((z.den : Int)*z.den) * objectiveNumerator p y ≤ ((y.den : Int)*y.den) * objectiveNumerator p z) ∧
    WithinFieldBudget p x y limit := by
  unfold checkFieldBudget at h
  simp only [Bool.and_eq_true] at h
  have full : (coversVolume nz ny nx p && check p y) = true := by rw [h.1.1.1, h.1.2]; rfl
  have domain := checkVolume_sound nz ny nx p y full
  refine ⟨domain.1, domain.2.1, (checkFeasible_iff p x).mp h.1.1.2, domain.2.2.1,
    domain.2.2.2, ?_⟩
  intro i hi
  exact of_decide_eq_true (List.all_eq_true.mp h.2 i hi)

/-- Zero is the lower median, expressed as counts on signed numerators. -/
def medianZero (p : Problem) (x : QField) : Bool :=
  let middle := (p.nodes.length - 1) / 2
  decide ((p.nodes.filter (fun i => decide (x.num i < 0))).length ≤ middle ∧
    middle < (p.nodes.filter (fun i => decide (x.num i ≤ 0))).length)

theorem checkLegacy_sound (nz ny nx : Nat) (p : Problem) (x y : QField) (limit : Budget)
    (ok : (checkFieldBudget nz ny nx p x y limit && medianZero p x && medianZero p y) = true) :
    medianZero p x = true ∧ medianZero p y = true ∧
    Feasible p x ∧
    (∀ z : QField, Feasible p z →
      ((z.den : Int)*z.den) * objectiveNumerator p y ≤ ((y.den : Int)*y.den) * objectiveNumerator p z) ∧
    WithinFieldBudget p x y limit := by
  simp only [Bool.and_eq_true] at ok
  have cert := checkFieldBudget_sound nz ny nx p x y limit ok.1.1
  exact ⟨ok.1.2, ok.2, cert.2.2.1, cert.2.2.2.2⟩

end WindingPilot.DualBound

#print axioms WindingPilot.DualBound.checkEquilibrium_iff
#print axioms WindingPilot.DualBound.exact_gap
#print axioms WindingPilot.DualBound.dual_lower_bound
#print axioms WindingPilot.DualBound.upper_bound

#print axioms WindingPilot.DualBound.accepts_sound
