import WindingPilot.Energy
import WindingPilot.GroupedEnergy

namespace WindingPilot.Optimality

open WindingPilot.Galerkin (total total_cons total_nil total_add total_scale)
open WindingPilot.Energy (Row Field)

/-- A finite grid field containing exact rationals with a positive common denominator.
Any finite vector of rationals can use a common denominator. -/
structure QField where
  num : Field
  den : Nat
  pos : 0 < den

/-- Fixed data and observation rows are supplied independently of the candidate.
An observation is the affine equation Σ_j coeff_j x_j = target with its own weight. -/
structure Problem where
  nodes : List Nat
  rows : List Row
  free : Nat → Bool
  anchors : QField

def Feasible (p : Problem) (x : QField) : Prop :=
  ∀ i ∈ p.nodes, p.free i = false →
    x.num i * (p.anchors.den : Int) = p.anchors.num i * (x.den : Int)

/-- Signed observation residual times the field's common denominator. -/
def deviation (p : Problem) (x : QField) (s : Row) : Int :=
  total p.nodes (fun i => s.coeff i * x.num i) - (x.den : Int) * s.target

/-- Divide by x.den² to recover the physical sum of squared residuals. -/
def objectiveNumerator (p : Problem) (x : QField) : Int :=
  total p.rows (fun s => (s.weight : Int) * (deviation p x s * deviation p x s))

/-- Half the derivative at free node i, times the field denominator. -/
def normalEntry (p : Problem) (x : QField) (i : Nat) : Int :=
  total p.rows (fun s => (s.weight : Int) * (deviation p x s * s.coeff i))

def Stationary (p : Problem) (x : QField) : Prop :=
  ∀ i ∈ p.nodes, p.free i = true → normalEntry p x i = 0

/-- The direction from x to y has denominator x.den * y.den. -/
def displacement (x y : QField) : Field :=
  fun i => (x.den : Int) * y.num i - (y.den : Int) * x.num i

theorem fixed_displacement_zero (p : Problem) (x y : QField)
    (hx : Feasible p x) (hy : Feasible p y) (i : Nat) (hi : i ∈ p.nodes) (fixed : p.free i = false) :
    displacement x y i = 0 := by
  have hf : (p.anchors.den : Int) ≠ 0 := by
    have := Int.ofNat_pos.mpr p.anchors.pos
    omega
  apply Int.eq_of_mul_eq_mul_right hf
  simp only [displacement, Int.zero_mul, Int.sub_mul, Int.mul_assoc, hx i hi fixed, hy i hi fixed]
  rw [show (x.den : Int) * (p.anchors.num i * y.den) =
           (y.den : Int) * (p.anchors.num i * x.den) by ac_rfl]
  omega

theorem response_displacement (p : Problem) (x y : QField) (s : Row) :
    Energy.response p.nodes s (displacement x y) =
      (x.den : Int) * deviation p y s - (y.den : Int) * deviation p x s := by
  have rowform : Energy.response p.nodes s (displacement x y) =
      (x.den : Int) * total p.nodes (fun i => s.coeff i * y.num i) -
      (y.den : Int) * total p.nodes (fun i => s.coeff i * x.num i) := by
    unfold Energy.response displacement
    rw [← total_scale, ← total_scale, ← Consensus.total_sub]
    apply congrArg (total p.nodes)
    funext i
    simp only [Int.mul_sub]
    ac_rfl
  rw [rowform]
  simp only [deviation, Int.mul_sub, Int.mul_left_comm (x.den : Int) (y.den : Int)]
  omega

theorem weighted_normal_dot (p : Problem) (x : QField) (d : Field) :
    total p.rows (fun s => (s.weight : Int) * (deviation p x s * Energy.response p.nodes s d)) =
      total p.nodes (fun i => normalEntry p x i * d i) := by
  have h (i : Nat) : normalEntry p x i = Energy.transposeRows p.rows (deviation p x) i := by
    unfold normalEntry Energy.transposeRows
    apply congrArg (total p.rows)
    funext s
    ac_rfl
  simp only [h]
  exact (Energy.dot_transposeRows p.nodes p.rows (deviation p x) d).symm

theorem feasible_normal_dot_zero (p : Problem) (x y : QField)
    (hx : Feasible p x) (hy : Feasible p y) (hstat : Stationary p x) :
    total p.rows (fun s => (s.weight : Int) *
        (deviation p x s * Energy.response p.nodes s (displacement x y))) = 0 := by
  rw [weighted_normal_dot]
  apply Consensus.total_zero_on
  intro i hi
  cases h : p.free i with
  | false => simp [fixed_displacement_zero p x y hx hy i hi h]
  | true => simp [hstat i hi h]

theorem row_gap (w u v a b : Int) :
    (a*a) * (w*(v*v)) =
      (b*b) * (w*(u*u)) + w*((a*v-b*u)*(a*v-b*u)) + (2*b)*(w*(u*(a*v-b*u))) := by
  rw [show 2*b = b+b by omega]
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg,
    Int.neg_neg, Int.neg_add, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  omega

/-- Identity for two rational fields, including the linear term, before imposing
stationarity. All energies have been placed over the squared common denominator. -/
theorem objective_gap (p : Problem) (x y : QField) :
    ((x.den : Int)*x.den) * objectiveNumerator p y =
      ((y.den : Int)*y.den) * objectiveNumerator p x +
      Energy.curvature p.nodes p.rows (displacement x y) +
      (2*(y.den : Int))* total p.nodes (fun i => normalEntry p x i * displacement x y i) := by
  rw [← weighted_normal_dot]
  unfold objectiveNumerator Energy.curvature Energy.coupling
  rw [← total_scale, ← total_scale, ← total_scale, ← total_add, ← total_add]
  apply congrArg (total p.rows)
  funext s
  rw [response_displacement]
  exact row_gap s.weight (deviation p x s) (deviation p y s) x.den y.den

/-- The physical loss difference between a stationary feasible x and any
feasible y equals the nonnegative curvature of their displacement. -/
theorem stationary_gap (p : Problem) (x y : QField)
    (hx : Feasible p x) (hstat : Stationary p x) (hy : Feasible p y) :
    ((x.den : Int)*x.den) * objectiveNumerator p y =
      ((y.den : Int)*y.den) * objectiveNumerator p x + Energy.curvature p.nodes p.rows (displacement x y) := by
  rw [objective_gap, ← weighted_normal_dot, feasible_normal_dot_zero p x y hx hy hstat]
  omega

/-- A feasible stationary field minimizes the exact weighted objective over ALL
rational fields satisfying the supplied anchors, at arbitrary denominators. -/
theorem stationary_global_minimum (p : Problem) (x : QField)
    (hx : Feasible p x) (hstat : Stationary p x) :
    ∀ y : QField, Feasible p y →
      ((y.den : Int)*y.den) * objectiveNumerator p x ≤ ((x.den : Int)*x.den) * objectiveNumerator p y := by
  intro y hy
  rw [stationary_gap p x y hx hstat hy]
  have := Energy.curvature_nonneg p.nodes p.rows (displacement x y)
  omega

/-- A finite checker over supplied observations, boundary values and candidate.
It verifies fixed values and the derivative at every free coordinate. -/
def check (p : Problem) (x : QField) : Bool :=
  p.nodes.all fun i =>
    if p.free i then normalEntry p x i == 0
    else x.num i * (p.anchors.den : Int) == p.anchors.num i * (x.den : Int)

theorem check_iff (p : Problem) (x : QField) :
    check p x = true ↔ Feasible p x ∧ Stationary p x := by
  constructor
  · intro h
    have hnodes := List.all_eq_true.mp h
    constructor
    · intro i hi fixed
      simpa [fixed] using hnodes i hi
    · intro i hi free
      simpa [free] using hnodes i hi
  · rintro ⟨hx, hs⟩
    apply List.all_eq_true.mpr
    intro i hi
    cases h : p.free i with
    | false => simp [h, hx i hi h]
    | true => simp [h, hs i hi h]

theorem check_certifies_global_minimum (p : Problem) (x : QField) (h : check p x = true) :
    Feasible p x ∧ ∀ y : QField, Feasible p y →
      ((y.den : Int)*y.den) * objectiveNumerator p x ≤ ((x.den : Int)*x.den) * objectiveNumerator p y := by
  obtain ⟨hx, hstat⟩ := (check_iff p x).mp h
  exact ⟨hx, stationary_global_minimum p x hx hstat⟩

/-- The independently specified ZYX shape fixes the complete, ordered domain. -/
def coversVolume (nz ny nx : Nat) (p : Problem) : Bool :=
  decide (0 < nz*ny*nx) && (p.nodes == List.range (nz*ny*nx))

theorem checkVolume_sound (nz ny nx : Nat) (p : Problem) (x : QField)
    (h : (coversVolume nz ny nx p && check p x) = true) :
    0 < nz*ny*nx ∧ p.nodes = List.range (nz*ny*nx) ∧ Feasible p x ∧
      ∀ y : QField, Feasible p y →
        ((y.den : Int)*y.den) * objectiveNumerator p x ≤ ((x.den : Int)*x.den) * objectiveNumerator p y := by
  simp only [coversVolume, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at h
  exact ⟨h.1.1, h.1.2, check_certifies_global_minimum p x h.2⟩

/-- A positive-weight row that distinguishes two fields witnesses strictly
positive curvature. This is the exact obstruction to uniqueness on free nodes. -/
theorem curvature_pos_of_witness (nodes : List Nat) (rows : List Row) (d : Field)
    (h : ∃ s ∈ rows, 0 < s.weight ∧ Energy.response nodes s d ≠ 0) :
    0 < Energy.curvature nodes rows d := by
  induction rows with
  | nil => simp at h
  | cons s rest ih =>
    obtain ⟨r, hr, hw, hseen⟩ := h
    change 0 < (s.weight : Int) * (Energy.response nodes s d * Energy.response nodes s d) +
        Energy.curvature nodes rest d
    rcases List.mem_cons.mp hr with heq | htail
    · subst r
      have hsq : 0 < Energy.response nodes s d * Energy.response nodes s d := by
        have := Energy.square_nonneg (Energy.response nodes s d)
        have := Int.mul_ne_zero hseen hseen
        omega
      have := Int.mul_pos (Int.ofNat_pos.mpr hw) hsq
      have := Energy.curvature_nonneg nodes rest d
      omega
    · have := ih ⟨r, htail, hw, hseen⟩
      have := Int.mul_nonneg (Int.ofNat_zero_le s.weight) (Energy.square_nonneg (Energy.response nodes s d))
      omega

theorem stationary_strict_of_witness (p : Problem) (x y : QField) (hx : Feasible p x)
    (hstat : Stationary p x) (hy : Feasible p y)
    (h : ∃ s ∈ p.rows, 0 < s.weight ∧ Energy.response p.nodes s (displacement x y) ≠ 0) :
    ((y.den : Int)*y.den) * objectiveNumerator p x < ((x.den : Int)*x.den) * objectiveNumerator p y := by
  rw [stationary_gap p x y hx hstat hy]
  have := curvature_pos_of_witness p.nodes p.rows (displacement x y) h
  omega

/-- Connect the independently stated affine objective to the pilot's energy
(even though one uses Cx-t and the other t-Cx). -/
theorem objective_eq_energy (p : Problem) (x : QField) :
    objectiveNumerator p x = Energy.energy p.nodes p.rows x.num x.den := by
  unfold objectiveNumerator Energy.energy
  apply congrArg (total p.rows)
  funext s
  have e : Energy.residual p.nodes s x.num x.den = - deviation p x s := by
    unfold Energy.residual Energy.response deviation
    omega
  simp only [e, Int.neg_mul_neg]

/-- Mixed independent and consensus data fit the same certificate, after the
common scaling established by GroupedEnergy.mixed_energy. -/
theorem check_certifies_mixed_minimum (p : Problem) (x : QField) (independent : List Row)
    (groups : List (List Consensus.Sample)) (hr : p.rows = GroupedEnergy.mixedRows independent groups)
    (h : check p x = true) :
    Feasible p x ∧ ∀ y : QField, Feasible p y →
      ((y.den : Int)*y.den) * GroupedEnergy.mixedNumerator p.nodes independent groups x.num x.den ≤
      ((x.den : Int)*x.den) * GroupedEnergy.mixedNumerator p.nodes independent groups y.num y.den := by
  have cert := check_certifies_global_minimum p x h
  refine ⟨cert.1, fun y hy => ?_⟩
  simpa only [objective_eq_energy, hr, GroupedEnergy.mixed_energy] using cert.2 y hy

end WindingPilot.Optimality
