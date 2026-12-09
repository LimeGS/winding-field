import WindingPilot.Galerkin

namespace WindingPilot.Consensus

open WindingPilot.Galerkin (total total_cons total_nil total_sub total_zero_on)

/-- One sample in one complete consensus group. Coefficients at repeated nodes
are already coalesced, as in the CSR matrix used by QuadraticConstraints. -/
structure Sample where
  weight : Nat
  coeff : Nat → Int
  target : Int

abbrev Field := Nat → Int

def mass (rows : List Sample) : Nat := (rows.map Sample.weight).sum

/-- Positive common denominator of every centered value in this group.
Python uses mean zero when the total weight is zero. -/
def denominator (rows : List Sample) : Nat := if mass rows = 0 then 1 else mass rows

def weightedSum (rows : List Sample) (v : Sample → Int) : Int :=
  total rows fun s => (s.weight : Int) * v s

/-- Numerator of v_s minus its weighted mean, in units of 1 / denominator.
In particular, the unweighted residual of a zero-mass group remains v_s. -/
def centered (rows : List Sample) (v : Sample → Int) (s : Sample) : Int :=
  if mass rows = 0 then v s else (mass rows : Int) * v s - weightedSum rows v

theorem denominator_pos (rows : List Sample) : 0 < denominator rows := by
  unfold denominator
  split <;> omega

/-- Product of the positive denominators of complete groups. Both the mixed residual
and the mixed objective use this unit before comparing integer numerators. -/
def commonDenominator : List (List Sample) → Nat
  | [] => 1
  | g :: gs => denominator g * commonDenominator gs

theorem commonDenominator_pos (groups : List (List Sample)) : 0 < commonDenominator groups := by
  induction groups with
  | nil => decide
  | cons g gs ih => exact Nat.mul_pos (denominator_pos g) ih

theorem weightedSum_sub (rows : List Sample) (v t : Sample → Int) :
    weightedSum rows (fun s => v s - t s) = weightedSum rows v - weightedSum rows t := by
  simp only [weightedSum, Int.mul_sub, total_sub]

theorem centered_sub (rows : List Sample) (v t : Sample → Int) (s : Sample) :
    centered rows (fun k => v k - t k) s = centered rows v s - centered rows t s := by
  unfold centered
  split
  · rfl
  · rw [weightedSum_sub, Int.mul_sub]; omega

def evaluate (nodes : List Nat) (s : Sample) (x : Field) : Int :=
  total nodes fun j => s.coeff j * x j

def joinField (inside : Nat → Bool) (current exterior : Field) (j : Nat) : Int :=
  if inside j then current j else exterior j

def interiorValue (nodes : List Nat) (inside : Nat → Bool) (s : Sample) (current : Field) : Int :=
  evaluate (nodes.filter inside) s current

def shiftedTarget (nodes : List Nat) (inside : Nat → Bool) (s : Sample) (exterior : Field) : Int :=
  s.target - evaluate (nodes.filter (fun j => !inside j)) s exterior

theorem evaluate_split (nodes : List Nat) (inside : Nat → Bool) (s : Sample)
    (current exterior : Field) :
    evaluate nodes s (joinField inside current exterior) =
      interiorValue nodes inside s current + evaluate (nodes.filter (fun j => !inside j)) s exterior := by
  induction nodes with
  | nil => simp [evaluate, interiorValue]
  | cons j js ih =>
    cases h : inside j <;>
      simp [interiorValue, evaluate, joinField, List.filter_cons, h] at ih ⊢ <;> omega

theorem localDeviation_eq_global (nodes : List Nat) (inside : Nat → Bool)
    (current exterior : Field) (s : Sample) :
    interiorValue nodes inside s current - shiftedTarget nodes inside s exterior =
      evaluate nodes s (joinField inside current exterior) - s.target := by
  rw [evaluate_split]
  unfold shiftedTarget
  omega

def globalResidual (nodes : List Nat) (rows : List Sample) (x : Field) (s : Sample) : Int :=
  centered rows (fun k => evaluate nodes k x - k.target) s

def localResidual (nodes : List Nat) (inside : Nat → Bool) (rows : List Sample)
    (current exterior : Field) (s : Sample) : Int :=
  centered rows (fun k => interiorValue nodes inside k current - shiftedTarget nodes inside k exterior) s

/-- Every sample's centered residual agrees, including samples with no crop
coefficient. Both lists of residuals use the weights and targets of the entire group. -/
theorem localResidual_eq_global (nodes : List Nat) (inside : Nat → Bool) (rows : List Sample)
    (current exterior : Field) (s : Sample) :
    localResidual nodes inside rows current exterior s =
      globalResidual nodes rows (joinField inside current exterior) s := by
  simp only [localResidual, globalResidual, localDeviation_eq_global]

/-- One column of Aᵀ times the weighted, centered vector. -/
def normalColumn (rows : List Sample) (column v : Sample → Int) : Int :=
  total rows fun s => column s * ((s.weight : Int) * centered rows v s)

theorem normalColumn_sub (rows : List Sample) (column v t : Sample → Int) :
    normalColumn rows column (fun s => v s - t s) =
      normalColumn rows column v - normalColumn rows column t := by
  simp only [normalColumn, centered_sub, Int.mul_sub, total_sub]

def globalEquation (nodes : List Nat) (rows : List Sample) (x : Field) (i : Nat) : Int :=
  total rows fun s => s.coeff i * ((s.weight : Int) * globalResidual nodes rows x s)

/-- The restriction computes matvec and rhs separately, using the local matrix
and the targets shifted by the exterior field. i is a global index in the crop. -/
def localEquation (nodes : List Nat) (inside : Nat → Bool) (rows : List Sample)
    (current exterior : Field) (i : Nat) : Int :=
  let column := fun s : Sample => if inside i then s.coeff i else 0
  normalColumn rows column (fun s => interiorValue nodes inside s current) -
    normalColumn rows column (fun s => shiftedTarget nodes inside s exterior)

/-- For an interior column, the local matvec minus rhs is the global normal
equation at the field obtained by updating the crop. The common positive
denominator is shared because every row of the group was retained. -/
theorem localEquation_eq_global (nodes : List Nat) (inside : Nat → Bool) (rows : List Sample)
    (current exterior : Field) (i : Nat) (hi : inside i = true) :
    localEquation nodes inside rows current exterior i =
      globalEquation nodes rows (joinField inside current exterior) i := by
  simp only [localEquation, hi, if_true]
  rw [← normalColumn_sub]
  simp only [normalColumn, globalEquation, localDeviation_eq_global, globalResidual]

/-- A group wholly disjoint from the crop contributes zero at each of its
columns and can be omitted. A merely exterior sample in a touched group does
not satisfy this group-level hypothesis. -/
theorem globalEquation_zero_of_no_column (nodes : List Nat) (rows : List Sample)
    (x : Field) (i : Nat) (h : ∀ s ∈ rows, s.coeff i = 0) :
    globalEquation nodes rows x i = 0 := by
  apply total_zero_on
  intro s hs
  simp [h s hs]

theorem weight_zero_of_mass_zero (rows : List Sample) (hm : mass rows = 0)
    (s : Sample) (hs : s ∈ rows) : s.weight = 0 := by
  induction rows with
  | nil => simp at hs
  | cons r rs ih =>
    change r.weight + mass rs = 0 at hm
    rcases List.mem_cons.mp hs with h | h
    · subst s; omega
    · exact ih (by omega) h

theorem zero_mass_residual (rows : List Sample) (hm : mass rows = 0) (v : Sample → Int) (s : Sample) :
    denominator rows = 1 ∧ centered rows v s = v s := by simp [denominator, centered, hm]

theorem zero_mass_equation (nodes : List Nat) (rows : List Sample) (hm : mass rows = 0)
    (x : Field) (i : Nat) : globalEquation nodes rows x i = 0 := by
  apply total_zero_on
  intro s hs
  simp [weight_zero_of_mass_zero rows hm s hs]

/-- After clearing the positive group mass, eliminating the mean gives a
diagonal weighted term minus the rank-one correction shared by all rows. -/
theorem positive_mass_equation (nodes : List Nat) (rows : List Sample) (h : 0 < mass rows)
    (x : Field) (i : Nat) :
    globalEquation nodes rows x i =
      (mass rows : Int) * total rows (fun s =>
        s.coeff i * ((s.weight : Int) * (evaluate nodes s x - s.target))) -
      total rows (fun s => s.coeff i * (s.weight : Int)) *
        weightedSum rows (fun s => evaluate nodes s x - s.target) := by
  simp only [globalEquation, globalResidual, centered, Nat.ne_of_gt h, if_false]
  rw [← Galerkin.total_scale, ← Galerkin.total_scale_right, ← total_sub]
  apply congrArg (total rows)
  funext s
  simp only [Int.mul_sub]
  ac_rfl

/-- Omitting the exterior-only sample gives a different local normal equation.
The full group's equation is -12/4, while the truncated group's is 0/1. -/
theorem exterior_sample_changes_equation :
    let a : Sample := ⟨1, fun j => if j = 0 then 1 else 0, 1⟩
    let b : Sample := ⟨3, fun j => if j = 1 then 1 else 0, -1⟩
    let equation := fun rows =>
      localEquation [0, 1] (fun j => j == 0) rows (fun _ => 1) (fun _ => 3) 0
    equation [a, b] = -12 ∧ denominator [a, b] = 4 ∧
    equation [a] = 0 ∧ denominator [a] = 1 := by decide


theorem weightedSum_add (rows : List Sample) (v t : Sample → Int) :
    weightedSum rows (fun s => v s + t s) = weightedSum rows v + weightedSum rows t := by
  simp only [weightedSum, Int.mul_add, Galerkin.total_add]

theorem weightedSum_const (rows : List Sample) (c : Int) :
    weightedSum rows (fun _ => c) = (mass rows : Int) * c := by
  induction rows with
  | nil => simp [weightedSum, mass]
  | cons r rs ih =>
    change (r.weight : Int) * c + weightedSum rs (fun _ => c) = ((r.weight + mass rs : Nat) : Int) * c
    rw [ih, Int.natCast_add, Int.add_mul]

theorem weightedSum_scale (rows : List Sample) (c : Int) (v : Sample → Int) :
    weightedSum rows (fun s => c * v s) = c * weightedSum rows v := by
  unfold weightedSum
  rw [← Galerkin.total_scale]
  apply congrArg (total rows)
  funext s
  change (s.weight : Int) * (c * v s) = c * ((s.weight : Int) * v s)
  ac_rfl

theorem weightedSum_offset_square (rows : List Sample) (v : Sample → Int) (c : Int) :
    weightedSum rows (fun s => (v s - c) * (v s - c)) =
      weightedSum rows (fun s => v s * v s) - c * weightedSum rows v -
      c * weightedSum rows v + (mass rows : Int) * (c * c) := by
  have expand (s : Sample) : (v s - c) * (v s - c) =
      v s * v s - c * v s - c * v s + c * c := by
    simp only [Int.sub_mul, Int.mul_sub, Int.mul_comm c (v s)]
    omega
  simp only [expand, weightedSum_add, weightedSum_sub, weightedSum_scale, weightedSum_const]
  ac_rfl

/-- Numerator of the Python weighted sum of squared centered deviations.
The energy in physical units has denominator (denominator rows)². -/
def centeredEnergy (rows : List Sample) (v : Sample → Int) : Int :=
  weightedSum rows fun s => centered rows v s * centered rows v s

/-- Sum over ordered pairs, including both orientations and the zero diagonals. -/
def orderedPairEnergy (rows : List Sample) (v : Sample → Int) : Int :=
  weightedSum rows fun s => weightedSum rows fun t => (v t - v s) * (v t - v s)

theorem orderedPairEnergy_expanded (rows : List Sample) (v : Sample → Int) :
    orderedPairEnergy rows v =
      (mass rows : Int) * weightedSum rows (fun s => v s * v s) -
      weightedSum rows v * weightedSum rows v - weightedSum rows v * weightedSum rows v +
      (mass rows : Int) * weightedSum rows (fun s => v s * v s) := by
  unfold orderedPairEnergy
  simp only [weightedSum_offset_square]
  have commute (s : Sample) : v s * weightedSum rows v = weightedSum rows v * v s := Int.mul_comm _ _
  simp only [commute, weightedSum_add, weightedSum_sub, weightedSum_scale, weightedSum_const]

theorem centeredEnergy_positive_mass (rows : List Sample) (h : 0 < mass rows) (v : Sample → Int) :
    centeredEnergy rows v =
      ((mass rows : Int) * mass rows) * weightedSum rows (fun s => v s * v s) -
      (mass rows : Int) * (weightedSum rows v * weightedSum rows v) := by
  unfold centeredEnergy
  simp only [centered, Nat.ne_of_gt h, if_false]
  rw [weightedSum_offset_square]
  have scaleSq (s : Sample) :
      ((mass rows : Int) * v s) * ((mass rows : Int) * v s) =
      ((mass rows : Int) * mass rows) * (v s * v s) := by ac_rfl
  simp only [scaleSq, weightedSum_scale, Int.mul_left_comm (weightedSum rows v) (mass rows : Int)]
  omega

theorem weightedSum_zero_of_mass_zero (rows : List Sample) (h : mass rows = 0) (v : Sample → Int) :
    weightedSum rows v = 0 := by
  apply total_zero_on
  intro s hs
  simp [weight_zero_of_mass_zero rows h s hs]

/-- For positive mass W, the physical centered energy is the ordered pair energy
divided by 2W. This cleared identity also holds for empty and all-zero groups. -/
theorem centered_energy_eq_pairs (rows : List Sample) (v : Sample → Int) :
    2 * centeredEnergy rows v = (mass rows : Int) * orderedPairEnergy rows v := by
  by_cases h : mass rows = 0
  · simp [centeredEnergy, weightedSum_zero_of_mass_zero rows h, h]
  · rw [centeredEnergy_positive_mass rows (by omega), orderedPairEnergy_expanded]
    simp only [Int.mul_add, Int.mul_sub]
    rw [Int.mul_assoc (mass rows : Int) (mass rows : Int)]
    omega

theorem weightedSum_square_nonnegative (rows : List Sample) (v : Sample → Int) :
    0 ≤ weightedSum rows (fun s => v s * v s) := by
  induction rows with
  | nil => simp [weightedSum]
  | cons s rows ih =>
    change 0 ≤ (s.weight : Int) * (v s * v s) + weightedSum rows (fun k => v k * v k)
    apply Int.add_nonneg _ ih
    apply Int.mul_nonneg (Int.ofNat_nonneg _) _
    by_cases h : 0 ≤ v s
    · exact Int.mul_nonneg h h
    · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

theorem centered_energy_nonnegative (rows : List Sample) (v : Sample → Int) :
    0 ≤ centeredEnergy rows v := weightedSum_square_nonnegative rows (centered rows v)

theorem zero_mass_energy (rows : List Sample) (h : mass rows = 0) (v : Sample → Int) :
    centeredEnergy rows v = 0 := weightedSum_zero_of_mass_zero rows h _

/-- Restricting a complete group preserves its energy at the joined field,
including the constant in the local objective from exterior-only rows. -/
theorem localEnergy_eq_global (nodes : List Nat) (inside : Nat → Bool) (rows : List Sample)
    (current exterior : Field) :
    centeredEnergy rows (fun s =>
      interiorValue nodes inside s current - shiftedTarget nodes inside s exterior) =
    centeredEnergy rows (fun s => evaluate nodes s (joinField inside current exterior) - s.target) := by
  simp only [localDeviation_eq_global]

def projectedSample (nodes : List Nat) (s : Sample) (free : Nat → Bool)
    (p : Galerkin.Transfer) (a : Nat) : Int :=
  total nodes fun i => s.coeff i * Galerkin.q free p i a

def ownedProjectedSample (block : Galerkin.Block) (s : Sample) (free : Nat → Bool)
    (p : Galerkin.Transfer) (a : Nat) : Int :=
  projectedSample block.owned s free p a

/-- Global coarse Galerkin entry `Qᵀ Mᵀ (W diag(w) - w wᵀ) M Q` for one consensus group,
cleared by the positive group denominator. -/
def globalGalerkinEntry (nodes : List Nat) (rows : List Sample) (free : Nat → Bool)
    (p : Galerkin.Transfer) (a b : Nat) : Int :=
  normalColumn rows (fun s => projectedSample nodes s free p a) (fun s => projectedSample nodes s free p b)

/-- Owned-core plus crop-and-exterior coarse Galerkin assembly for one consensus group.
Only blocks whose owned core touches at least one sample in the group contribute; exterior free
endpoints outside the block crop retain their coefficients. -/
def assembledGalerkinEntry (nodes : List Nat) (blocks : List Galerkin.Block) (rows : List Sample)
    (free : Nat → Bool) (p : Galerkin.Transfer) (a b : Nat) : Int :=
  total blocks fun block =>
    if rows.any (fun s => block.owned.any (fun i => s.coeff i != 0)) then
      normalColumn rows
        (fun s => ownedProjectedSample block s free p a)
        (fun s =>
          projectedSample (nodes.filter block.inCrop) s free p b +
          projectedSample (nodes.filter (fun i => !block.inCrop i)) s free p b)
    else 0

/-- Partitioned two-level coarse assembly for a complete consensus group reproduces each entry
of the global consensus Galerkin matrix. -/
theorem assembledGalerkin_eq_global (nodes : List Nat) (blocks : List Galerkin.Block)
    (rows : List Sample) (free : Nat → Bool) (p : Galerkin.Transfer) (a b : Nat)
    (partition : (blocks.flatMap Galerkin.Block.owned).Perm nodes) :
    assembledGalerkinEntry nodes blocks rows free p a b =
      globalGalerkinEntry nodes rows free p a b := by
  have perBlock :
      assembledGalerkinEntry nodes blocks rows free p a b =
        total blocks fun block =>
          normalColumn rows
            (fun s => ownedProjectedSample block s free p a)
            (fun s => projectedSample nodes s free p b) := by
    unfold assembledGalerkinEntry
    apply Galerkin.total_congr_on
    intro block _hb
    have splitRight :
        (fun s =>
          projectedSample (nodes.filter block.inCrop) s free p b +
          projectedSample (nodes.filter (fun i => !block.inCrop i)) s free p b) =
        (fun s => projectedSample nodes s free p b) := by
      funext s
      exact Galerkin.split_crop nodes block.inCrop (fun i => s.coeff i * Galerkin.q free p i b)
    rw [splitRight]
    by_cases touched : rows.any (fun s => block.owned.any (fun i => s.coeff i != 0)) = true
    · simp [touched]
    · have untouch : rows.any (fun s => block.owned.any (fun i => s.coeff i != 0)) = false := by
        cases h : rows.any (fun s => block.owned.any (fun i => s.coeff i != 0)) <;> simp_all
      simp only [untouch, Bool.false_eq_true, ↓reduceIte]
      symm
      apply total_zero_on
      intro s hs
      have zeroCoeff : ∀ i ∈ block.owned, s.coeff i = 0 := by
        intro i hi
        by_cases hz : s.coeff i = 0
        · exact hz
        · have seen : rows.any (fun r => block.owned.any (fun j => r.coeff j != 0)) = true :=
            List.any_eq_true.mpr ⟨s, hs, List.any_eq_true.mpr ⟨i, hi, by simp [hz]⟩⟩
          simp [seen] at untouch
      have zeroOwned : ownedProjectedSample block s free p a = 0 := by
        apply total_zero_on
        intro i hi
        simp [zeroCoeff i hi]
      simp [zeroOwned]
  rw [perBlock]
  unfold normalColumn globalGalerkinEntry
  rw [Galerkin.total_swap]
  apply Galerkin.total_congr_on
  intro s _hs
  rw [Galerkin.total_scale_right]
  congr 1
  unfold ownedProjectedSample projectedSample
  rw [Galerkin.total_owned]
  exact Galerkin.total_perm partition _

/-- After clearing the positive group mass `W`, the consensus coarse Galerkin entry equals
`W * (M Q)ᵀ diag(w) (M Q) - (wᵀ M Q)ᵀ (wᵀ M Q)` (the rank-one group-mean projection). -/
theorem globalGalerkin_rank_one (nodes : List Nat) (rows : List Sample) (h : 0 < mass rows)
    (free : Nat → Bool) (p : Galerkin.Transfer) (a b : Nat) :
    globalGalerkinEntry nodes rows free p a b =
      (mass rows : Int) * total rows (fun s =>
        (s.weight : Int) * (projectedSample nodes s free p a * projectedSample nodes s free p b)) -
      weightedSum rows (fun s => projectedSample nodes s free p a) *
        weightedSum rows (fun s => projectedSample nodes s free p b) := by
  simp only [globalGalerkinEntry, normalColumn, centered, Nat.ne_of_gt h, ↓reduceIte]
  unfold weightedSum
  rw [← Galerkin.total_scale, ← Galerkin.total_scale_right, ← total_sub]
  apply congrArg (total rows)
  funext s
  simp only [Int.mul_sub]
  ac_rfl

/-- Assembled consensus coarse Galerkin matrix is symmetric before solver symmetrization. -/
theorem assembledGalerkin_symmetric (nodes : List Nat) (blocks : List Galerkin.Block)
    (rows : List Sample) (free : Nat → Bool) (p : Galerkin.Transfer) (a b : Nat)
    (partition : (blocks.flatMap Galerkin.Block.owned).Perm nodes) :
    assembledGalerkinEntry nodes blocks rows free p a b =
      assembledGalerkinEntry nodes blocks rows free p b a := by
  rw [assembledGalerkin_eq_global nodes blocks rows free p a b partition,
      assembledGalerkin_eq_global nodes blocks rows free p b a partition]
  by_cases hm : mass rows = 0
  · have zleft : globalGalerkinEntry nodes rows free p a b = 0 := by
      apply total_zero_on
      intro s hs
      simp [weight_zero_of_mass_zero rows hm s hs]
    have zright : globalGalerkinEntry nodes rows free p b a = 0 := by
      apply total_zero_on
      intro s hs
      simp [weight_zero_of_mass_zero rows hm s hs]
    rw [zleft, zright]
  · rw [globalGalerkin_rank_one nodes rows (by omega) free p a b,
        globalGalerkin_rank_one nodes rows (by omega) free p b a]
    have quad :
        total rows (fun s =>
          (s.weight : Int) * (projectedSample nodes s free p a * projectedSample nodes s free p b)) =
        total rows (fun s =>
          (s.weight : Int) * (projectedSample nodes s free p b * projectedSample nodes s free p a)) := by
      apply congrArg (total rows)
      funext s
      ac_rfl
    rw [quad, Int.mul_comm (weightedSum rows (fun s => projectedSample nodes s free p a))]

end WindingPilot.Consensus
