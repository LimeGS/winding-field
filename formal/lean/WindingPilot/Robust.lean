import WindingPilot.DualBound

namespace WindingPilot.Robust

open WindingPilot.Optimality
open WindingPilot.Galerkin (total total_scale)
open WindingPilot.Consensus (total_sub)
open WindingPilot.Energy (Row)
open WindingPilot.DualBound (Budget checkFeasible checkFeasible_iff)

inductive Loss where
  | square
  | huber (delta : Nat)
  | lowerHinge

def score (model : Loss) (den : Nat) (u : Int) : Int :=
  match model with
  | .square => u
  | .huber δ => min (max u (-((δ : Int) * den))) ((δ : Int) * den)
  | .lowerHinge => min u 0

def legal (model : Loss) (den : Nat) (s : Int) : Prop :=
  match model with
  | .square => True
  | .huber δ => -((δ : Int) * den) ≤ s ∧ s ≤ (δ : Int) * den
  | .lowerHinge => s ≤ 0

def dualTerm (s u : Int) : Int := (s+s)*u - s*s

def penalty (model : Loss) (den : Nat) (u : Int) : Int :=
  dualTerm (score model den u) u

theorem score_legal (model : Loss) (den : Nat) (u : Int) :
    legal model den (score model den u) := by
  cases model with
  | square => trivial
  | lowerHinge => exact Int.min_le_right _ _
  | huber delta =>
    unfold legal score
    have nonnegative := Int.mul_nonneg (Int.ofNat_zero_le delta) (Int.ofNat_zero_le den)
    exact ⟨Int.le_min.mpr ⟨Int.le_max_right _ _, by omega⟩, Int.min_le_right _ _⟩

theorem score_product (model : Loss) (den : Nat) (u s : Int) (hs : legal model den s) :
    0 ≤ (score model den u - s) * (u - score model den u) := by
  cases model with
  | square => simp [score]
  | lowerHinge =>
    change s ≤ 0 at hs
    by_cases h : u ≤ 0
    · simp [score, Int.min_eq_left h]
    · simp only [score, Int.min_eq_right (show 0 ≤ u by omega)]
      exact Int.mul_nonneg (by omega) (by omega)
  | huber delta =>
    let d : Int := (delta : Int) * den
    have hd : 0 ≤ d := Int.mul_nonneg (Int.ofNat_zero_le delta) (Int.ofNat_zero_le den)
    change -d ≤ s ∧ s ≤ d at hs
    change 0 ≤ (min (max u (-d)) d - s) * (u - min (max u (-d)) d)
    by_cases below : u ≤ -d
    · rw [Int.max_eq_right below, Int.min_eq_left (show -d ≤ d by omega)]
      exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)
    · rw [Int.max_eq_left (show -d ≤ u by omega)]
      by_cases above : d ≤ u
      · rw [Int.min_eq_right above]
        exact Int.mul_nonneg (by omega) (by omega)
      · rw [Int.min_eq_left (show u ≤ d by omega)]
        simp

theorem dual_difference (c s u : Int) :
    dualTerm c u - dualTerm s u = (c-s)*(c-s) + ((c-s)+(c-s))*(u-c) := by
  simp only [dualTerm, Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul,
    Int.mul_neg, Int.neg_neg, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  omega

theorem dual_lower (model : Loss) (den : Nat) (u s : Int) (hs : legal model den s) :
    dualTerm s u ≤ penalty model den u := by
  have h := score_product model den u s hs
  have sq := Energy.square_nonneg (score model den u - s)
  have hh := Int.add_nonneg sq (Int.add_nonneg h h)
  rw [← Int.add_mul, ← dual_difference] at hh
  unfold penalty
  omega

theorem legal_scale (model : Loss) (den k : Nat) (s : Int) (h : legal model den s) :
    legal model (den*k) ((k : Int)*s) := by
  cases model with
  | square => trivial
  | lowerHinge =>
    exact Int.mul_nonpos_of_nonneg_of_nonpos (Int.ofNat_zero_le k) h
  | huber delta =>
    unfold legal at h ⊢
    have low := Int.mul_le_mul_of_nonneg_left h.1 (Int.ofNat_zero_le k)
    have high := Int.mul_le_mul_of_nonneg_left h.2 (Int.ofNat_zero_le k)
    have perm : (delta : Int) * (den*k : Nat) = (k : Int) * ((delta : Int) * den) := by
      simp only [Int.natCast_mul]
      ac_rfl
    rw [Int.mul_neg] at low
    change -(↑delta * ↑(den * k)) ≤ ↑k * s ∧ ↑k * s ≤ ↑delta * ↑(den * k)
    rw [perm]
    exact ⟨low, high⟩

theorem scale_min (k : Nat) (u v : Int) :
    min ((k : Int)*u) ((k : Int)*v) = (k : Int)*min u v := by
  by_cases h : u ≤ v
  · rw [Int.min_eq_left h, Int.min_eq_left (Int.mul_le_mul_of_nonneg_left h (Int.ofNat_zero_le k))]
  · have h' : v ≤ u := by omega
    rw [Int.min_eq_right h', Int.min_eq_right (Int.mul_le_mul_of_nonneg_left h' (Int.ofNat_zero_le k))]

theorem scale_max (k : Nat) (u v : Int) :
    max ((k : Int)*u) ((k : Int)*v) = (k : Int)*max u v := by
  by_cases h : u ≤ v
  · rw [Int.max_eq_right h, Int.max_eq_right (Int.mul_le_mul_of_nonneg_left h (Int.ofNat_zero_le k))]
  · have h' : v ≤ u := by omega
    rw [Int.max_eq_left h', Int.max_eq_left (Int.mul_le_mul_of_nonneg_left h' (Int.ofNat_zero_le k))]

theorem score_scale (model : Loss) (den k : Nat) (u : Int) :
    score model (den*k) ((k : Int)*u) = (k : Int)*score model den u := by
  cases model with
  | square => rfl
  | lowerHinge => simpa [score] using scale_min k u 0
  | huber delta =>
    simp only [score]
    rw [show (delta : Int) * (den*k : Nat) = (k : Int) * ((delta : Int) * den) by
      simp only [Int.natCast_mul]; ac_rfl]
    rw [← Int.mul_neg, scale_max, scale_min]

theorem dual_scale (k s u : Int) : dualTerm (k*s) (k*u) = (k*k)*dualTerm s u := by
  simp only [dualTerm, Int.mul_sub, ← Int.mul_add]
  congr 1 <;> ac_rfl

theorem penalty_scale (model : Loss) (den k : Nat) (u : Int) :
    penalty model (den*k) ((k : Int)*u) = ((k : Int)*k)*penalty model den u := by
  unfold penalty
  rw [score_scale, dual_scale]

/-- Evaluate the scaled objective on a joint field, including free group centers. -/
def objective (p : Problem) (model : Row → Loss) (x : QField) : Int :=
  total p.rows fun r => (r.weight : Int) * penalty (model r) x.den (deviation p x r)

def scoreAt (p : Problem) (model : Row → Loss) (x : QField) (r : Row) : Int :=
  score (model r) x.den (deviation p x r)

def checkStationary (p : Problem) (model : Row → Loss) (x : QField) : Bool :=
  checkFeasible p x && p.nodes.all (fun i =>
    !p.free i || Energy.transposeRows p.rows (scoreAt p model x) i == 0)

theorem support_difference (model : Loss) (a b : Nat) (u v : Int) :
    ((b : Int)*b) * penalty model a u +
      (2*(b : Int)) * (score model a u * ((a : Int)*v - (b : Int)*u)) ≤
      ((a : Int)*a) * penalty model b v := by
  have hz := legal_scale model a b _ (score_legal model a u)
  have h := dual_lower model (a*b) ((a : Int)*v) ((b : Int)*score model a u) hz
  rw [Nat.mul_comm a b, penalty_scale] at h
  change ((b : Int)*b) * dualTerm (score model a u) u +
    (2*(b : Int)) * (score model a u * ((a : Int)*v - (b : Int)*u)) ≤
    ((a : Int)*a) * penalty model b v
  rw [show (2 : Int) = 1+1 by omega]
  unfold dualTerm at h ⊢
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.one_mul, Int.neg_mul,
    Int.mul_neg, Int.neg_neg, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] at h ⊢
  omega

theorem stationary_minimum (p : Problem) (model : Row → Loss) (x y : QField)
    (hx : checkStationary p model x = true) (hy : Feasible p y) :
    ((y.den : Int)*y.den) * objective p model x ≤
      ((x.den : Int)*x.den) * objective p model y := by
  unfold checkStationary at hx
  rw [Bool.and_eq_true] at hx
  have hxf := (checkFeasible_iff p x).mp hx.1
  have zero : total p.rows (fun r => (r.weight : Int) *
      (scoreAt p model x r * Energy.response p.nodes r (displacement x y))) = 0 := by
    rw [← Energy.dot_transposeRows]
    apply Consensus.total_zero_on
    intro i hi
    cases hf : p.free i
    · simp [fixed_displacement_zero p x y hxf hy i hi hf]
    · have hs := List.all_eq_true.mp hx.2 i hi
      simp [hf] at hs
      simp [hs]
  have rowwise (r : Row) :
      ((y.den : Int)*y.den) * ((r.weight : Int) * penalty (model r) x.den (deviation p x r)) +
        (2*(y.den : Int)) * ((r.weight : Int) *
          (scoreAt p model x r * Energy.response p.nodes r (displacement x y))) ≤
      ((x.den : Int)*x.den) * ((r.weight : Int) * penalty (model r) y.den (deviation p y r)) := by
    have h := Int.mul_le_mul_of_nonneg_left
       (support_difference (model r) x.den y.den (deviation p x r) (deviation p y r))
       (Int.ofNat_zero_le r.weight)
    rw [response_displacement]
    simp only [scoreAt, Int.mul_add, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] at h ⊢
    exact h
  have sumLE (rows : List Row) :
      total rows (fun r =>
        ((y.den : Int)*y.den) * ((r.weight : Int) * penalty (model r) x.den (deviation p x r)) +
        (2*(y.den : Int)) * ((r.weight : Int) *
          (scoreAt p model x r * Energy.response p.nodes r (displacement x y)))) ≤
      total rows (fun r =>
        ((x.den : Int)*x.den) * ((r.weight : Int) * penalty (model r) y.den (deviation p y r))) := by
    induction rows with
    | nil => simp
    | cons r rs ih => exact Int.add_le_add (rowwise r) ih
  have h := sumLE p.rows
  rw [WindingPilot.Galerkin.total_add, total_scale, total_scale, total_scale, zero,
    Int.mul_zero, Int.add_zero] at h
  exact h

/-- This checker certifies an upper gap against every feasible joint comparison.
The field component of the reference minimizes the profiled objective. -/
def checkGap (nz ny nx centers : Nat) (p : Problem) (model : Row → Loss)
    (x y : QField) (budget : Budget) : Bool :=
  decide (0 < nz*ny*nx) && (p.nodes == List.range (nz*ny*nx + centers)) &&
    checkFeasible p x && checkStationary p model y &&
    decide ((budget.den : Int) *
      (((y.den : Int)*y.den) * objective p model x - ((x.den : Int)*x.den) * objective p model y) ≤
      (budget.num : Int) * ((x.den : Int)*x.den) * ((y.den : Int)*y.den))

theorem checkGap_sound (nz ny nx centers : Nat) (p : Problem) (model : Row → Loss)
    (x y : QField) (budget : Budget) (ok : checkGap nz ny nx centers p model x y budget = true) :
    Feasible p x ∧
    ∀ z : QField, Feasible p z → (budget.den : Int) *
      (((z.den : Int)*z.den) * objective p model x - ((x.den : Int)*x.den) * objective p model z) ≤
      (budget.num : Int) * ((x.den : Int)*x.den) * ((z.den : Int)*z.den) := by
  unfold checkGap at ok
  simp only [Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at ok
  refine ⟨(checkFeasible_iff p x).mp ok.1.1.2, ?_⟩
  intro z hz
  have min := stationary_minimum p model y z ok.1.2 hz
  have a := Int.mul_le_mul_of_nonneg_left min
    (Int.mul_nonneg (Int.ofNat_zero_le x.den) (Int.ofNat_zero_le x.den))
  have b := Int.mul_le_mul_of_nonneg_left a (Int.ofNat_zero_le budget.den)
  have c := Int.mul_le_mul_of_nonneg_left ok.2
    (Int.mul_nonneg (Int.ofNat_zero_le z.den) (Int.ofNat_zero_le z.den))
  apply Int.le_of_mul_le_mul_left _ (Int.mul_pos (Int.ofNat_lt.mpr y.pos) (Int.ofNat_lt.mpr y.pos))
  simp only [Int.mul_sub, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] at b c ⊢
  omega

end WindingPilot.Robust
