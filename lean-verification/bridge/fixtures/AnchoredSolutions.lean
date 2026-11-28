import WindingPilot.DualBound

namespace AnchoredSolutions

open WindingPilot.Optimality WindingPilot.DualBound

private def exponent (word : Nat) := word / 2^52 % 2048

private def significand (word : Nat) : Int :=
  let magnitude : Nat := word % 2^52 + (if exponent word = 0 then 0 else 2^52)
  if word / 2^63 = 0 then (magnitude : Int) else -(magnitude : Int)

private def denominatorPower (word : Nat) :=
  if significand word = 0 then 0 else if exponent word = 0 then 1074 else 1075 - exponent word

/-- Interpret two finite IEEE 754 binary64 words with a common power-of-two denominator. -/
def saved (a b : Nat)
    (_ : a < 2^64 ∧ b < 2^64 ∧ exponent a < 2047 ∧ exponent b < 2047) : QField :=
  let power := max (denominatorPower a) (denominatorPower b)
  let numerator := fun w => significand w * (2 : Int)^(power - denominatorPower w + (exponent w - 1075))
  ⟨fun i => if i = 0 then numerator a else numerator b, 2^power, Nat.pow_pos (by decide)⟩

/-- E(a,b) = (b-a-1)² + weight*(b-2)², with a pinned to anchor. -/
def problem (anchor : Int) (weight : Nat) : Problem :=
  ⟨[0, 1], [⟨1, fun i => if i = 0 then -1 else 1, 1⟩,
             ⟨weight, fun i => if i = 1 then 1 else 0, 2⟩],
    fun i => i != 0, ⟨fun _ => anchor, 1, by decide⟩⟩

-- For a=0, weight=2, the edge and absolute residuals at b=5/3 are 2/3 and -1/3.
-- Their weighted sum vanishes on the free node, independently of the candidate.
def witness : Witness := ⟨fun row => if row.weight = 1 then 2 else -1, 3, by decide⟩
def budget : Budget := ⟨1, 10^28, by decide⟩

/-- E(x) ≤ E(y) + limit for every feasible y, with all denominators cleared. -/
def WithinBudget (p : Problem) (x : QField) (limit : Budget) : Prop :=
  Feasible p x ∧ ∀ y : QField, Feasible p y →
    (limit.den : Int) * (((y.den : Int) * y.den) * objectiveNumerator p x -
      ((x.den : Int) * x.den) * objectiveNumerator p y) ≤
      (limit.num : Int) * (((x.den : Int) * x.den) * ((y.den : Int) * y.den))

/-- The absolute soft observation determines the offset; both nodes remain free. -/
def absoluteProblem : Problem :=
  ⟨List.range 2, [⟨1, fun i => if i = 0 then -1 else 1, 0⟩,
                  ⟨1, fun i => if i = 1 then 1 else 0, 2⟩],
    fun _ => true, ⟨fun _ => 0, 1, by decide⟩⟩

def zeroFlux : Witness := ⟨fun _ => 0, 1, by decide⟩
def zeroBudget : Budget := ⟨0, 1, by decide⟩

end AnchoredSolutions
