import WindingPilot.Galerkin

namespace WindingPilot.Residual

open WindingPilot.Galerkin

abbrev Field := Nat → Int

/-- One independent observation with a signed interpolation row and its oriented target. -/
structure Row extends Stencil where
  target : Int

/-- The physical sample at a sweep snapshot. A pending free node still needs its coarse
increment; the store already contains the current value at a committed free node.
Prescribed values are read from the boundary data at both kinds of node. -/
def physical (free pending : Nat → Bool) (prescribed stored correction : Field) : Field :=
  fun i => if free i then (if pending i then stored i + correction i else stored i) else prescribed i

def reference (free : Nat → Bool) (prescribed : Field) : Field :=
  fun i => if free i then 0 else prescribed i

theorem physical_fixed (free pending : Nat → Bool) (prescribed stored correction : Field)
    (i : Nat) (fixed : free i = false) :
    physical free pending prescribed stored correction i = prescribed i := by
  simp [physical, fixed]

theorem physical_free (free pending : Nat → Bool) (prescribed stored correction : Field)
    (i : Nat) (unfixed : free i = true) :
    physical free pending prescribed stored correction i =
      if pending i then stored i + correction i else stored i := by
  simp [physical, unfixed]

/-- Writing the physical values of any set of nodes and clearing their pending flags
preserves every physical read. This describes materializing the correction alone. -/
theorem materialize_preserves_read (free pending written : Nat → Bool)
    (prescribed stored correction : Field) :
    physical free (fun i => pending i && !written i) prescribed
      (fun i => if written i then physical free pending prescribed stored correction i else stored i)
      correction = physical free pending prescribed stored correction := by
  funext i
  cases hf : free i <;> cases hp : pending i <;> cases hw : written i <;> simp [physical, hf, hp, hw]

theorem reference_from_sweep (free pending : Nat → Bool) (prescribed stored correction : Field) :
    reference free (physical free pending prescribed stored correction) = reference free prescribed := by
  funext i
  cases h : free i <;> simp [reference, physical, h]

def rowValue (domain : List Nat) (r : Row) (x : Field) : Int :=
  total domain fun j => r.coeff j * x j

/-- All rows, full targets, and a full field give the fine right-hand side minus its action. -/
def globalResidual (nodes : List Nat) (rows : List Row) (free : Nat → Bool) (x : Field) (i : Nat) : Int :=
  if free i then
    total rows (fun r => r.weight * r.coeff i * r.target) -
    total rows (fun r => r.weight * r.coeff i * rowValue nodes r x)
  else 0

/-- An independent row can be omitted when its stencil has no nonzero coefficient in the crop. -/
def touchesCrop (nodes : List Nat) (block : Block) (r : Row) : Bool :=
  nodes.any fun j => block.inCrop j && (r.coeff j != 0)

/-- An exterior coefficient contributes to the target at the value read for this specific field. -/
def localTarget (nodes : List Nat) (block : Block) (r : Row) (x : Field) : Int :=
  r.target - rowValue (nodes.filter (fun j => !block.inCrop j)) r x

def localResidual (nodes : List Nat) (rows : List Row) (block : Block)
    (free : Nat → Bool) (x : Field) (i : Nat) : Int :=
  if free i then
    total (rows.filter (touchesCrop nodes block)) (fun r =>
      r.weight * r.coeff i * (localTarget nodes block r x - rowValue (nodes.filter block.inCrop) r x))
  else 0

theorem crop_row_defect (nodes : List Nat) (block : Block) (r : Row) (x : Field) :
    localTarget nodes block r x - rowValue (nodes.filter block.inCrop) r x =
      r.target - rowValue nodes r x := by
  have h := split_crop nodes block.inCrop (fun j => r.coeff j * x j)
  unfold localTarget rowValue
  omega

theorem total_filter_zero (xs : List α) (keep : α → Bool) (f : α → Int)
    (omitted : ∀ a ∈ xs, keep a = false → f a = 0) : total (xs.filter keep) f = total xs f := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    have tail := ih (fun b hb => omitted b (List.mem_cons_of_mem a hb))
    cases h : keep a with
    | false => simp [List.filter_cons, h, tail, omitted a (by simp) h]
    | true => simp [List.filter_cons, h, tail]

theorem total_sub (xs : List α) (f g : α → Int) :
    total xs (fun a => f a - g a) = total xs f - total xs g := by
  induction xs with
  | nil => simp
  | cons a xs ih => simp only [total_cons, ih]; omega

/-- A retained row reconstructs the entire affine defect. Every omitted row has
coefficient zero at this crop node, so omitting it also preserves the fine residual. -/
theorem local_eq_global (nodes : List Nat) (rows : List Row) (block : Block)
    (free : Nat → Bool) (x : Field) (i : Nat) (member : i ∈ nodes) (inside : block.inCrop i = true) :
    localResidual nodes rows block free x i = globalResidual nodes rows free x i := by
  cases h : free i with
  | false => simp [localResidual, globalResidual, h]
  | true =>
    simp only [localResidual, globalResidual, h, if_true, crop_row_defect, Int.mul_sub]
    rw [← total_sub]
    apply total_filter_zero
    intro r _ omitted
    have coef : r.coeff i = 0 := by
      by_cases hz : r.coeff i = 0
      · exact hz
      · have seen : touchesCrop nodes block r = true :=
          List.any_eq_true.mpr ⟨i, member, by simp [inside, hz]⟩
        simp [seen] at omitted
    simp [coef]

def globalRhs (nodes : List Nat) (rows : List Row) (free : Nat → Bool)
    (x : Field) (p : Transfer) (a : Nat) : Int :=
  total nodes fun i => q free p i a * globalResidual nodes rows free x i

def assembledRhs (nodes : List Nat) (rows : List Row) (blocks : List Block) (free : Nat → Bool)
    (x : Field) (p : Transfer) (a : Nat) : Int :=
  total blocks fun b => total b.owned fun i => q free p i a * localResidual nodes rows b free x i

def globalNormSq (nodes : List Nat) (rows : List Row) (free : Nat → Bool) (x : Field) : Int :=
  total nodes fun i => (globalResidual nodes rows free x i)^2

def assembledNormSq (nodes : List Nat) (rows : List Row) (blocks : List Block)
    (free : Nat → Bool) (x : Field) : Int :=
  total blocks fun b => total b.owned fun i => (localResidual nodes rows b free x i)^2

def OwnedInCrop (blocks : List Block) : Prop :=
  ∀ b ∈ blocks, ∀ i ∈ b.owned, b.inCrop i = true

theorem total_congr_on (xs : List α) (f g : α → Int) (equal : ∀ x ∈ xs, f x = g x) :
    total xs f = total xs g := by
  apply congrArg List.sum
  exact List.map_congr_left equal

/-- Summing any per-node observable of these residuals over owned nodes is partition invariant. -/
theorem owned_residual_sum (nodes : List Nat) (rows : List Row) (blocks : List Block)
    (free : Nat → Bool) (x : Field) (observe : Nat → Int → Int)
    (partition : (blocks.flatMap Block.owned).Perm nodes) (crops : OwnedInCrop blocks) :
    (total blocks fun b => total b.owned fun i => observe i (localResidual nodes rows b free x i)) =
    (total nodes fun i => observe i (globalResidual nodes rows free x i)) := by
  rw [← total_perm partition, ← total_owned]
  apply total_congr_on
  intro b hb
  apply total_congr_on
  intro i hi
  have member : i ∈ nodes := partition.mem_iff.mp (List.mem_flatMap.mpr ⟨b, hb, hi⟩)
  rw [local_eq_global nodes rows b free x i member (crops b hb i hi)]

theorem assembled_rhs_eq_global (nodes : List Nat) (rows : List Row) (blocks : List Block)
    (free : Nat → Bool) (x : Field) (p : Transfer) (a : Nat)
    (partition : (blocks.flatMap Block.owned).Perm nodes) (crops : OwnedInCrop blocks) :
    assembledRhs nodes rows blocks free x p a = globalRhs nodes rows free x p a :=
  owned_residual_sum nodes rows blocks free x (fun i v => q free p i a * v) partition crops

theorem assembled_norm_sq_eq_global (nodes : List Nat) (rows : List Row) (blocks : List Block)
    (free : Nat → Bool) (x : Field)
    (partition : (blocks.flatMap Block.owned).Perm nodes) (crops : OwnedInCrop blocks) :
    assembledNormSq nodes rows blocks free x = globalNormSq nodes rows free x :=
  owned_residual_sum nodes rows blocks free x (fun _ v => v^2) partition crops

/-- The denominator squared for a sweep is the global residual norm squared at
prescribed anchors and zero free nodes, for every partition, iterate and visit state. -/
theorem reference_norm_partition_sweep (nodes : List Nat) (rows : List Row) (blocks : List Block)
    (free pending : Nat → Bool) (prescribed stored correction : Field)
    (partition : (blocks.flatMap Block.owned).Perm nodes) (crops : OwnedInCrop blocks) :
    assembledNormSq nodes rows blocks free (reference free (physical free pending prescribed stored correction)) =
      globalNormSq nodes rows free (reference free prescribed) := by
  rw [reference_from_sweep, assembled_norm_sq_eq_global _ _ _ _ _ partition crops]

/-- Linear part of a stencil response to adding a direction to the fine field. -/
theorem rowValue_add (nodes : List Nat) (r : Row) (x d : Field) :
    rowValue nodes r (fun i => x i + d i) = rowValue nodes r x + rowValue nodes r d := by
  simp only [rowValue, Int.mul_add, total_add]

theorem global_residual_shift (nodes : List Nat) (rows : List Row) (free : Nat → Bool)
    (x d : Field) (i : Nat) :
    globalResidual nodes rows free (fun j => x j + d j) i =
      globalResidual nodes rows free x i -
        (if free i then total rows (fun r => r.weight * r.coeff i * rowValue nodes r d) else 0) := by
  cases h : free i <;> simp [globalResidual, h, rowValue_add, Int.mul_add, total_add, Int.sub_sub]

/-- The change of the projected residual along one masked prolongator column is the
corresponding column of the already verified Galerkin matrix, with negative sign. -/
theorem rhs_shift_galerkin_column (nodes : List Nat) (rows : List Row) (free : Nat → Bool)
    (x : Field) (p : Transfer) (a b : Nat) :
    globalRhs nodes rows free (fun j => x j + q free p j b) p a =
      globalRhs nodes rows free x p a - globalEntry nodes (rows.map Row.toStencil) free p a b := by
  have move_mask (i : Nat) (s : Int) :
      q free p i a * (if free i then s else 0) = q free p i a * s := by
    cases h : free i <;> simp [q, h]
  simp only [globalRhs, global_residual_shift, Int.mul_sub, total_sub, move_mask]
  apply congrArg (_ - ·)
  simp only [← total_scale]
  rw [total_swap, global_factored]
  unfold total
  rw [List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro r _
  change total nodes (fun i => q free p i a * (r.weight * r.coeff i * rowValue nodes r (fun j => q free p j b))) =
    r.weight * rowColumn nodes r.toStencil free p a * rowColumn nodes r.toStencil free p b
  unfold rowColumn
  rw [← total_scale nodes r.weight (fun i => r.coeff i * q free p i a), ← total_scale_right]
  apply total_congr_on
  intro i _
  change q free p i a * (r.weight * r.coeff i * rowValue nodes r (fun j => q free p j b)) =
    r.weight * (r.coeff i * q free p i a) * rowValue nodes r (fun j => q free p j b)
  ac_rfl

end WindingPilot.Residual
