namespace WindingPilot.Owned

/-- A saved numerator paired with an optional prescribed anchor numerator.
Bounded leaves keep kernel evaluation of field lookups local. -/
inductive FieldValues where
  | leaf (entries : List (Int × Option Int))
  | split (leftSize : Nat) (left right : FieldValues)

def FieldValues.entry : FieldValues → Nat → Int × Option Int
  | .leaf entries, i => entries[i]?.getD (0, none)
  | .split k left right, i => if i < k then left.entry i else right.entry (i - k)

/-- Count the actual values and check every split offset against its left child. -/
def FieldValues.checkedSize : FieldValues → Option Nat
  | .leaf entries => some entries.length
  | .split k left right => do
    let l ← left.checkedSize
    let r ← right.checkedSize
    if l = k then some (l + r) else none

def FieldValues.flatten : FieldValues → List (Int × Option Int)
  | .leaf entries => entries
  | .split _ left right => left.flatten ++ right.flatten

/-- With validated splits, fast lookups agree with the flat ZYX sequence. -/
theorem fieldValues_lookup (tree : FieldValues) (n : Nat)
    (valid : tree.checkedSize = some n) :
    tree.flatten.length = n ∧ ∀ i, tree.entry i = tree.flatten[i]?.getD (0, none) := by
  induction tree generalizing n with
  | leaf entries =>
    exact ⟨Option.some.inj valid, fun _ => rfl⟩
  | split k l r hl hr =>
    cases lhs : l.checkedSize with
    | none => simp [FieldValues.checkedSize, lhs] at valid
    | some nl =>
      cases rhs : r.checkedSize with
      | none => simp [FieldValues.checkedSize, lhs, rhs] at valid
      | some nr =>
        by_cases eq : nl = k
        · have size : nl + nr = n := by simpa [FieldValues.checkedSize, lhs, rhs, eq] using valid
          obtain ⟨llen, lget⟩ := hl nl lhs
          obtain ⟨rlen, rget⟩ := hr nr rhs
          refine ⟨by simpa [FieldValues.flatten, llen, rlen] using size, ?_⟩
          intro i
          by_cases smaller : i < k
          · have bound : i < l.flatten.length := by simpa [llen, eq] using smaller
            simp [FieldValues.entry, FieldValues.flatten, smaller, List.getElem?_append_left bound, lget]
          · have bound : l.flatten.length ≤ i := by omega
            simp [FieldValues.entry, FieldValues.flatten, smaller, List.getElem?_append_right bound, llen, eq, rget]
        · simp [FieldValues.checkedSize, lhs, rhs, eq] at valid

end WindingPilot.Owned
