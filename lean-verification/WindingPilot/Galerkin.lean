import Std

namespace WindingPilot.Galerkin

/-- A weighted row of the fine operator. Grid edges have two signed coefficients;
interpolated fibre pairs use the difference of two interpolation stencils. -/
structure Stencil where
  weight : Int
  coeff : Nat → Int

/-- Owned nodes partition the grid; crops may overlap and omit remote fibre endpoints. -/
structure Block where
  owned : List Nat
  inCrop : Nat → Bool

abbrev Transfer := Nat → Nat → Int

def total {α : Type} (xs : List α) (f : α → Int) : Int :=
  (xs.map f).sum

@[simp] theorem total_nil (f : α → Int) : total [] f = 0 := rfl

@[simp] theorem total_cons (x : α) (xs : List α) (f : α → Int) :
    total (x :: xs) f = f x + total xs f := rfl

theorem total_add (xs : List α) (f g : α → Int) :
    total xs (fun x => f x + g x) = total xs f + total xs g := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp only [total_cons, ih]; omega

theorem total_zero (xs : List α) : total xs (fun _ => 0) = 0 := by
  induction xs <;> simp_all

theorem total_scale (xs : List α) (c : Int) (f : α → Int) :
    total xs (fun x => c * f x) = c * total xs f := by
  induction xs <;> simp_all [Int.mul_add]

theorem total_scale_right (xs : List α) (f : α → Int) (c : Int) :
    total xs (fun x => f x * c) = total xs f * c := by
  simpa only [Int.mul_comm] using total_scale xs c f

theorem total_swap (xs : List α) (ys : List β) (f : α → β → Int) :
    total xs (fun x => total ys (f x)) = total ys (fun y => total xs (fun x => f x y)) := by
  induction xs with
  | nil => simp only [total_nil, total_zero]
  | cons x xs ih => simp only [total_cons, total_add, ih]

theorem total_append (xs ys : List α) (f : α → Int) :
    total (xs ++ ys) f = total xs f + total ys f := by
  induction xs with
  | nil => simp
  | cons x xs ih => simp [ih, Int.add_assoc]

theorem total_owned (blocks : List Block) (f : Nat → Int) :
    total blocks (fun block => total block.owned f) = total (blocks.flatMap Block.owned) f := by
  induction blocks with
  | nil => simp
  | cons x xs ih => simp [ih, total_append]

theorem total_perm {xs ys : List α} (h : xs.Perm ys) (f : α → Int) : total xs f = total ys f := by
  induction h with
  | nil => rfl
  | cons x h ih => simp [ih]
  | swap => simp only [total_cons]; omega
  | trans h₁ h₂ ih₁ ih₂ => exact ih₁.trans ih₂

theorem split_crop (nodes : List Nat) (inside : Nat → Bool) (f : Nat → Int) :
    total (nodes.filter inside) f + total (nodes.filter (fun i => !inside i)) f = total nodes f := by
  induction nodes with
  | nil => simp
  | cons i ns ih => cases h : inside i <;> simp [h, ih, List.filter_cons, Int.add_assoc, Int.add_left_comm, Int.add_comm] at *

def q (free : Nat → Bool) (p : Transfer) (i a : Nat) : Int := if free i then p i a else 0

def rowColumn (nodes : List Nat) (r : Stencil) (free : Nat → Bool) (p : Transfer) (a : Nat) :=
  total nodes fun i => r.coeff i * q free p i a

def fineEntry (rows : List Stencil) (i j : Nat) : Int :=
  total rows fun r => r.weight * (r.coeff i * r.coeff j)

/-- Dense reference for the masked triple product. -/
def globalEntry (nodes : List Nat) (rows : List Stencil) (free : Nat → Bool) (p : Transfer) (a b : Nat) : Int :=
  total nodes fun i => total nodes fun j => q free p i a * fineEntry rows i j * q free p j b

/-- A local contribution visits only owned rows on the left and reconstructs the right
column through interior and exterior reads of the masked prolongator. -/
def assembledEntry (nodes : List Nat) (blocks : List Block) (rows : List Stencil)
    (free : Nat → Bool) (p : Transfer) (a b : Nat) : Int :=
  total blocks fun block => total rows fun r =>
    r.weight * rowColumn block.owned r free p a *
      (rowColumn (nodes.filter block.inCrop) r free p b +
       rowColumn (nodes.filter (fun i => !block.inCrop i)) r free p b)

theorem split_column (nodes : List Nat) (block : Block) (r : Stencil) (free : Nat → Bool)
    (p : Transfer) (b : Nat) :
    rowColumn (nodes.filter block.inCrop) r free p b +
    rowColumn (nodes.filter (fun i => !block.inCrop i)) r free p b = rowColumn nodes r free p b :=
  split_crop nodes block.inCrop _

theorem move_inner_sum (xs : List α) (ys : List β) (zs : List γ) (f : α → β → γ → Int) :
    total xs (fun x => total ys (fun y => total zs (f x y))) =
    total zs (fun z => total xs (fun x => total ys (fun y => f x y z))) := by
  calc
    _ = total xs (fun x => total zs (fun z => total ys (fun y => f x y z))) := by
      apply congrArg (total xs)
      funext x
      exact total_swap ys zs (f x)
    _ = _ := total_swap xs zs _

theorem product_of_totals (xs : List α) (ys : List β) (f : α → Int) (g : β → Int) (w : Int) :
    w * total xs f * total ys g = total xs (fun i => total ys (fun j => w * f i * g j)) := by
  rw [← total_scale xs w f, ← total_scale_right xs _ (total ys g)]
  apply congrArg (total xs)
  funext i
  exact (total_scale ys (w * f i) g).symm

theorem global_factored (nodes : List Nat) (rows : List Stencil) (free : Nat → Bool)
    (p : Transfer) (a b : Nat) :
    globalEntry nodes rows free p a b =
      total rows (fun r => r.weight * rowColumn nodes r free p a * rowColumn nodes r free p b) := by
  unfold globalEntry fineEntry
  simp only [← total_scale, ← total_scale_right]
  rw [move_inner_sum]
  apply congrArg (total rows)
  funext r
  unfold rowColumn
  rw [product_of_totals]
  apply congrArg (total nodes)
  funext i
  apply congrArg (total nodes)
  funext j
  ac_rfl

/-- If the owned lists permute the fine list, the raw block matrix equals
the dense triple product entrywise, for every mask, crop and pair of coarse columns. -/
theorem assembled_eq_global (nodes : List Nat) (blocks : List Block) (rows : List Stencil)
    (free : Nat → Bool) (p : Transfer) (a b : Nat) (partition : (blocks.flatMap Block.owned).Perm nodes) :
    assembledEntry nodes blocks rows free p a b = globalEntry nodes rows free p a b := by
  rw [global_factored]
  unfold assembledEntry
  simp only [split_column]
  rw [total_swap]
  apply congrArg (total rows)
  funext r
  rw [total_scale_right, total_scale]
  unfold rowColumn
  rw [total_owned, total_perm partition]

/-- Symmetry holds for the raw assembly, before any numerical symmetrization. -/
theorem assembled_symmetric (nodes : List Nat) (blocks : List Block) (rows : List Stencil)
    (free : Nat → Bool) (p : Transfer) (a b : Nat) (partition : (blocks.flatMap Block.owned).Perm nodes) :
    assembledEntry nodes blocks rows free p a b = assembledEntry nodes blocks rows free p b a := by
  rw [assembled_eq_global _ _ _ _ _ _ _ partition, assembled_eq_global _ _ _ _ _ _ _ partition,
      global_factored, global_factored]
  apply congrArg (total rows)
  funext row
  ac_rfl

/-- An integer encoding with common scales for the weights, stencil coefficients and
prolongation. Each matrix entry carries the factor weightScale * (rowScale * pScale)². -/
theorem global_scaled (nodes : List Nat) (rows : List Stencil) (free : Nat → Bool)
    (p : Transfer) (a b : Nat) (weightScale rowScale pScale : Int) :
    globalEntry nodes (rows.map fun r => ⟨weightScale * r.weight, fun i => rowScale * r.coeff i⟩)
      free (fun i c => pScale * p i c) a b =
    (weightScale * (rowScale * pScale) * (rowScale * pScale)) * globalEntry nodes rows free p a b := by
  have mask (i c : Nat) :
      q free (fun j k => pScale * p j k) i c = pScale * q free p i c := by
    cases h : free i <;> simp [q, h]
  have col (r : Stencil) (c : Nat) :
      rowColumn nodes ⟨weightScale * r.weight, fun i => rowScale * r.coeff i⟩ free
        (fun i j => pScale * p i j) c =
      (rowScale * pScale) * rowColumn nodes r free p c := by
    unfold rowColumn
    rw [← total_scale]
    apply congrArg (total nodes)
    funext i
    rw [mask]
    change (rowScale * r.coeff i) * (pScale * q free p i c) = (rowScale * pScale) * (r.coeff i * q free p i c)
    ac_rfl
  rw [global_factored, global_factored, ← total_scale]
  unfold total
  rw [List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro r _
  simp only [Function.comp_apply, col]
  ac_rfl

end WindingPilot.Galerkin
