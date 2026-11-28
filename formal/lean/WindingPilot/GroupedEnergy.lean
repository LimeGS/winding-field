import WindingPilot.Consensus
import WindingPilot.Energy

namespace WindingPilot.GroupedEnergy

open WindingPilot.Galerkin (total total_cons total_nil)
open WindingPilot.Consensus (Sample mass centered denominator weightedSum centeredEnergy evaluate commonDenominator commonDenominator_pos)

theorem centered_scale (rows : List Sample) (v : Sample → Int) (k : Int) (s : Sample) :
    centered rows (fun t => k * v t) s = k * centered rows v s := by
  unfold centered
  split
  · rfl
  · rw [Consensus.weightedSum_scale, Int.mul_sub, Int.mul_left_comm]

theorem centered_add (rows : List Sample) (v t : Sample → Int) (s : Sample) :
    centered rows (fun k => v k + t k) s = centered rows v s + centered rows t s := by
  unfold centered
  split
  · rfl
  · rw [Consensus.weightedSum_add, Int.mul_add]; omega

theorem centered_zero (rows : List Sample) (s : Sample) : centered rows (fun _ => 0) s = 0 := by
  simp [centered, weightedSum, Galerkin.total_zero]

/-- Each transformed coefficient and target is a centered numerator over the
same positive denominator. Exterior-only samples remain in both means. -/
def transformedRow (rows : List Sample) (s : Sample) : Energy.Row :=
  ⟨s.weight, fun i => centered rows (fun k => k.coeff i) s, centered rows Sample.target s⟩

theorem transformed_response (nodes : List Nat) (rows : List Sample) (s : Sample) (x : Energy.Field) :
    Energy.response nodes (transformedRow rows s) x = centered rows (fun k => evaluate nodes k x) s := by
  induction nodes with
  | nil => simp [Energy.response, evaluate, centered_zero]
  | cons j js ih =>
    change centered rows (fun k => k.coeff j) s * x j + Energy.response js (transformedRow rows s) x =
      centered rows (fun k => k.coeff j * x j + evaluate js k x) s
    rw [ih, centered_add]
    apply congrArg (· + _)
    simp only [Int.mul_comm _ (x j), centered_scale]

theorem transformed_residual (nodes : List Nat) (rows : List Sample) (s : Sample) (x : Energy.Field)
    (fieldDen : Int) :
    Energy.residual nodes (transformedRow rows s) x fieldDen =
      -(centered rows (fun k => evaluate nodes k x - fieldDen * k.target) s) := by
  unfold Energy.residual
  rw [transformed_response, Consensus.centered_sub, centered_scale]
  change fieldDen * centered rows Sample.target s - _ = -(_ - fieldDen * centered rows Sample.target s)
  omega

/-- This identity connects the complete group's physical objective to the
exact row type accepted by the line-step theorems. Its denominator is D²,
where D is the group's denominator. A rational trial field additionally
contributes its own squared denominator. -/
theorem transformed_energy (nodes : List Nat) (rows : List Sample) (x : Energy.Field) (fieldDen : Int) :
    Energy.energy nodes (rows.map (transformedRow rows)) x fieldDen =
      centeredEnergy rows (fun s => evaluate nodes s x - fieldDen * s.target) := by
  unfold Energy.energy centeredEnergy weightedSum total
  rw [List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro s _
  simp only [Function.comp_apply, transformed_residual, Int.neg_mul_neg]
  rfl

/-- Scaling the whole row's units also scales its target. -/
def scaleRow (c : Nat) (r : Energy.Row) : Energy.Row :=
  ⟨r.weight, fun i => (c : Int) * r.coeff i, (c : Int) * r.target⟩

theorem scale_response (nodes : List Nat) (c : Nat) (r : Energy.Row) (x : Energy.Field) :
    Energy.response nodes (scaleRow c r) x = (c : Int) * Energy.response nodes r x := by
  unfold Energy.response
  rw [← Galerkin.total_scale]
  apply congrArg (total nodes)
  funext j
  change ((c : Int) * r.coeff j) * x j = c * (r.coeff j * x j)
  ac_rfl

theorem scale_residual (nodes : List Nat) (c : Nat) (r : Energy.Row) (x : Energy.Field) (fieldDen : Int) :
    Energy.residual nodes (scaleRow c r) x fieldDen = (c : Int) * Energy.residual nodes r x fieldDen := by
  unfold Energy.residual
  rw [scale_response, Int.mul_sub]
  change fieldDen * ((c : Int) * r.target) - _ = (c : Int) * (fieldDen * r.target) - _
  rw [Int.mul_left_comm fieldDen]

theorem scale_energy (nodes : List Nat) (rows : List Energy.Row) (c : Nat) (x : Energy.Field)
    (fieldDen : Int) :
    Energy.energy nodes (rows.map (scaleRow c)) x fieldDen =
      ((c : Int) * c) * Energy.energy nodes rows x fieldDen := by
  unfold Energy.energy
  rw [← Galerkin.total_scale]
  unfold total
  rw [List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro r _
  simp only [Function.comp_apply, scale_residual]
  change (r.weight : Int) * (((c : Int) * _) * ((c : Int) * _)) = (c * (c : Int)) * (r.weight * (_ * _))
  ac_rfl

theorem denominator_dvd_common (groups : List (List Sample)) (g : List Sample) (hg : g ∈ groups) :
    denominator g ∣ commonDenominator groups := by
  induction groups with
  | nil => simp at hg
  | cons t ts ih =>
    rcases List.mem_cons.mp hg with h | h
    · subst t; exact Nat.dvd_mul_right _ _
    · exact Nat.dvd_trans (ih h) (Nat.dvd_mul_left _ _)

theorem group_scale_exact (groups : List (List Sample)) (g : List Sample) (hg : g ∈ groups) :
    (commonDenominator groups / denominator g) * denominator g = commonDenominator groups :=
  Nat.div_mul_cancel (denominator_dvd_common groups g hg)

/-- One row system for independent observations and any number of groups. All its
rows are expressed in a common unit, so they can be passed together to Energy. -/
def mixedRows (independent : List Energy.Row) (groups : List (List Sample)) : List Energy.Row :=
  let k := commonDenominator groups
  independent.map (scaleRow k) ++ groups.flatMap fun g =>
    (g.map (transformedRow g)).map (scaleRow (k / denominator g))

theorem flat_energy (nodes : List Nat) (xs : List α) (f : α → List Energy.Row) (x : Energy.Field)
    (fieldDen : Int) :
    Energy.energy nodes (xs.flatMap f) x fieldDen = total xs (fun a => Energy.energy nodes (f a) x fieldDen) := by
  induction xs with
  | nil => rfl
  | cons s xs ih =>
    simp only [List.flatMap_cons, Energy.energy, Galerkin.total_append, total_cons] at ih ⊢
    rw [ih]

def mixedNumerator (nodes : List Nat) (independent : List Energy.Row) (groups : List (List Sample))
    (x : Energy.Field) (fieldDen : Int) : Int :=
  let k := commonDenominator groups
  ((k : Int) * k) * Energy.energy nodes independent x fieldDen +
    total groups fun g =>
      let m : Int := (k / denominator g : Nat)
      (m * m) * centeredEnergy g (fun s => evaluate nodes s x - fieldDen * s.target)

/-- The squared-energy numerator has the one common denominator K² for every
group and independent row. For a trial field with denominator b, its physical
energy is this numerator over K² b². -/
theorem mixed_energy (nodes : List Nat) (independent : List Energy.Row) (groups : List (List Sample))
    (x : Energy.Field) (fieldDen : Int) :
    Energy.energy nodes (mixedRows independent groups) x fieldDen =
      mixedNumerator nodes independent groups x fieldDen := by
  unfold mixedRows mixedNumerator
  dsimp only
  change total (_ ++ _) _ = _
  rw [Galerkin.total_append]
  change Energy.energy nodes _ x fieldDen + Energy.energy nodes _ x fieldDen = _
  rw [scale_energy, flat_energy]
  simp only [scale_energy, transformed_energy]

theorem mixed_local_nonincrease (nodes : List Nat) (independent : List Energy.Row) (groups : List (List Sample))
    (x cropDelta : Energy.Field) (owned free : Nat → Bool) :
    let rows := mixedRows independent groups
    let d := Energy.committed owned free cropDelta
    let a := Energy.localStep (Energy.gain nodes rows x d) (Energy.curvature nodes rows d)
    mixedNumerator nodes independent groups (Energy.advance x d a) a.den ≤
      a.den * a.den * mixedNumerator nodes independent groups x 1 := by
  simpa only [mixed_energy] using
    Energy.committed_energy_nonincrease nodes (mixedRows independent groups) x cropDelta owned free

theorem mixed_coarse_nonincrease (nodes coarseNodes : List Nat) (independent : List Energy.Row)
    (groups : List (List Sample)) (x e : Energy.Field) (free : Nat → Bool) (p : Nat → Nat → Int) :
    let rows := mixedRows independent groups
    let d := Energy.prolonged coarseNodes free p e
    let a := Energy.coarseStep (Energy.gain nodes rows x d) (Energy.curvature nodes rows d)
    mixedNumerator nodes independent groups (Energy.advance x d a) a.den ≤
      a.den * a.den * mixedNumerator nodes independent groups x 1 := by
  simpa only [mixed_energy] using
    Energy.coarse_energy_nonincrease nodes coarseNodes (mixedRows independent groups) x e free p

theorem scaled_order (k a b : Int) (hk : 0 < k) : k*a ≤ k*b ↔ a ≤ b := by
  constructor
  · intro hab
    by_cases h : a ≤ b
    · exact h
    · have := Int.mul_lt_mul_of_pos_left (show b < a by omega) hk
      omega
  · exact fun h => Int.mul_le_mul_of_nonneg_left h (by omega)

/-- Multiplying the objective by a positive common unit preserves the rational
local step; the numerator and denominator need not have been reduced. -/
theorem local_step_scale (k g c : Int) (hk : 0 < k) :
    let a := Energy.localStep g c
    let b := Energy.localStep (k*g) (k*c)
    a.num * b.den = b.num * a.den := by
  have zero (z : Int) : k*z ≤ 0 ↔ z ≤ 0 := by simpa using scaled_order k z 0 hk
  have twice : k*c ≤ k*g + k*g ↔ c ≤ g + g := by rw [← Int.mul_add]; exact scaled_order k c (g+g) hk
  by_cases hc : c ≤ 0 <;> by_cases half : c ≤ g+g <;> by_cases hg : g ≤ 0 <;>
    simp [Energy.localStep, zero, twice, hc, half, hg, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]

theorem coarse_step_scale (k g c : Int) (hk : 0 < k) :
    let a := Energy.coarseStep g c
    let b := Energy.coarseStep (k*g) (k*c)
    a.num * b.den = b.num * a.den := by
  have zero (z : Int) : k*z ≤ 0 ↔ z ≤ 0 := by simpa using scaled_order k z 0 hk
  have threshold : k*c ≤ k*g ↔ c ≤ g := scaled_order k c g hk
  by_cases hc : c ≤ 0 <;> by_cases hg : g ≤ 0 <;> by_cases cap : c ≤ g <;>
    simp [Energy.coarseStep, zero, threshold, hc, hg, cap, Int.mul_assoc, Int.mul_comm, Int.mul_left_comm]

end WindingPilot.GroupedEnergy
