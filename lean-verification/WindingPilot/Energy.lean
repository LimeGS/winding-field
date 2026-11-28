import WindingPilot.Galerkin

/-! Exact least squares for a *committed* field update. Field values, row targets,
coefficients and weights are represented after clearing common denominators.
Only the step itself needs an explicit numerator and positive denominator. -/
namespace WindingPilot.Energy

open WindingPilot.Galerkin (total total_cons total_zero total_scale total_scale_right total_swap)

abbrev Field := Nat → Int

structure Row where
  weight : Nat
  coeff : Field
  target : Int

structure Step where
  num : Int
  den : Int
  deriving Repr, DecidableEq

def response (nodes : List Nat) (row : Row) (x : Field) : Int :=
  total nodes fun i => row.coeff i * x i

def residual (nodes : List Nat) (row : Row) (x : Field) (scale : Int) : Int :=
  scale * row.target - response nodes row x

/-- Twice the conventional least-squares objective. Scaling the field numerators
by a common denominator also scales every target by that denominator. -/
def energy (nodes : List Nat) (rows : List Row) (x : Field) (scale : Int) : Int :=
  total rows fun r =>
    let z := residual nodes r x scale
    (r.weight : Int) * (z * z)

def gain (nodes : List Nat) (rows : List Row) (x d : Field) : Int :=
  total rows fun r => (r.weight : Int) * (residual nodes r x 1 * response nodes r d)

def coupling (nodes : List Nat) (rows : List Row) (u v : Field) : Int :=
  total rows fun r => (r.weight : Int) * (response nodes r u * response nodes r v)

def curvature (nodes : List Nat) (rows : List Row) (d : Field) : Int :=
  coupling nodes rows d d

def advance (x d : Field) (a : Step) : Field :=
  fun i => a.den * x i + a.num * d i

/-- Owned, free nodes are the only components of the local solve that move.
The starting field already contains the declared Dirichlet values. -/
def committed (owned free : Nat → Bool) (cropDelta : Field) : Field :=
  fun i => if owned i && free i then cropDelta i else 0

theorem committed_outside (owned free : Nat → Bool) (cropDelta : Field) (i : Nat)
    (h : owned i = false ∨ free i = false) : committed owned free cropDelta i = 0 := by
  rcases h with h | h <;> simp [committed, h]

/-- A coarse correction moves every free node by its row of the prolongator. -/
def prolonged (coarseNodes : List Nat) (free : Nat → Bool) (p : Nat → Nat → Int) (e : Field) : Field :=
  fun i => if free i then total coarseNodes (fun j => p i j * e j) else 0

-- Expand integer polynomials with distributivity and normalize the commutative monomials.
local macro "poly" : tactic => `(tactic| (
  simp only [Int.sub_eq_add_neg, Int.add_mul, Int.mul_add, Int.neg_mul, Int.mul_neg,
    Int.neg_neg, Int.neg_add, Int.one_mul, Int.mul_one, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm]
  <;> omega))

theorem response_advance (nodes : List Nat) (r : Row) (x d : Field) (a : Step) :
    response nodes r (advance x d a) = a.den * response nodes r x + a.num * response nodes r d := by
  induction nodes with
  | nil => simp [response, total]
  | cons i is ih =>
    simp only [response, total_cons] at ih ⊢
    rw [ih]
    dsimp [advance]
    poly

theorem residual_advance (nodes : List Nat) (r : Row) (x d : Field) (a : Step) :
    residual nodes r (advance x d a) a.den = a.den * residual nodes r x 1 - a.num * response nodes r d := by
  simp only [residual, response_advance, Int.one_mul]
  poly

/-- The energy identity follows by expanding each weighted squared residual and
adding the rows. It holds for any direction, including one truncated at a block face. -/
theorem energy_identity (nodes : List Nat) (rows : List Row) (x d : Field) (a : Step) :
    energy nodes rows (advance x d a) a.den =
      a.den * a.den * energy nodes rows x 1 +
        a.num * (a.num * curvature nodes rows d - a.den * (gain nodes rows x d + gain nodes rows x d)) := by
  induction rows with
  | nil => simp [energy, curvature, coupling, gain, total]
  | cons r rs ih =>
    simp only [energy, curvature, coupling, gain, total_cons] at ih ⊢
    rw [ih, residual_advance]
    poly

theorem square_nonneg (z : Int) : 0 ≤ z * z := by
  by_cases h : 0 ≤ z
  · exact Int.mul_nonneg h h
  · exact Int.mul_nonneg_of_nonpos_of_nonpos (by omega) (by omega)

theorem curvature_nonneg (nodes : List Nat) (rows : List Row) (d : Field) :
    0 ≤ curvature nodes rows d := by
  induction rows with
  | nil => exact Int.le_refl 0
  | cons r rs ih =>
    exact Int.add_nonneg (Int.mul_nonneg (Int.ofNat_zero_le _) (square_nonneg _)) ih

/-- The local policy keeps a full step whenever its energy does not increase,
including equality. The coarse policy always takes the clipped line minimizer. -/
def localStep (g c : Int) : Step :=
  if c ≤ 0 then ⟨0, 1⟩ else if c ≤ g + g then ⟨1, 1⟩ else if g ≤ 0 then ⟨0, 1⟩ else ⟨g, c⟩

def coarseStep (g c : Int) : Step :=
  if c ≤ 0 then ⟨0, 1⟩ else if g ≤ 0 then ⟨0, 1⟩ else if c ≤ g then ⟨1, 1⟩ else ⟨g, c⟩

/-- A step is in [0,1] and satisfies the sign condition for the exact quadratic change.
Zero needs no hypothesis on the directional gain. -/
def Safe (g c : Int) (a : Step) : Prop :=
  0 < a.den ∧ 0 ≤ a.num ∧ a.num ≤ a.den ∧ (a.num = 0 ∨ a.num * c ≤ a.den * (g + g))

theorem zero_safe (g c : Int) : Safe g c ⟨0, 1⟩ := by simp [Safe]

theorem one_safe (g c : Int) (h : c ≤ g + g) : Safe g c ⟨1, 1⟩ := by simpa [Safe] using h

theorem stationary_safe (g c : Int) (hg : 0 < g) (hc : g ≤ c) : Safe g c ⟨g, c⟩ := by
  change 0 < c ∧ 0 ≤ g ∧ g ≤ c ∧ (g = 0 ∨ g * c ≤ c * (g + g))
  refine ⟨by omega, by omega, hc, Or.inr ?_⟩
  rw [Int.mul_comm g c]
  exact Int.mul_le_mul_of_nonneg_left (by omega) (by omega)

theorem localStep_safe (g c : Int) : Safe g c (localStep g c) := by
  unfold localStep
  split
  · exact zero_safe _ _
  · split
    · exact one_safe _ _ (by assumption)
    · split
      · exact zero_safe _ _
      · exact stationary_safe _ _ (by omega) (by omega)

theorem coarseStep_safe (g c : Int) : Safe g c (coarseStep g c) := by
  unfold coarseStep
  split
  · exact zero_safe _ _
  · split
    · exact zero_safe _ _
    · split
      · exact one_safe _ _ (by omega)
      · exact stationary_safe _ _ (by omega) (by omega)

theorem nonpositive_step (g c : Int) (h : c ≤ 0 ∨ g ≤ 0) :
    localStep g c = ⟨0, 1⟩ ∧ coarseStep g c = ⟨0, 1⟩ := by
  by_cases hc : c ≤ 0
  · simp [localStep, coarseStep, hc]
  · have hg : g ≤ 0 := h.resolve_left hc
    have hn : ¬ c ≤ g + g := by omega
    simp [localStep, coarseStep, hc, hg, hn]

/-- The cleared numerator of the energy difference at `a.num / a.den`. -/
def change (g c : Int) (a : Step) : Int :=
  a.num * (a.num * c - a.den * (g + g))

/-- For positive curvature the coarse rule attains the least energy change among
all rational steps in [0,1]. Denominators are cleared on both sides. -/
theorem coarseStep_minimizes_change (g c : Int) (b : Step) (hc : 0 < c)
    (hb : 0 < b.den) (hn : 0 ≤ b.num) (hi : b.num ≤ b.den) :
    let a := coarseStep g c
    b.den * b.den * change g c a ≤ a.den * a.den * change g c b := by
  simp only [coarseStep, show ¬ c ≤ 0 by omega, if_false]
  by_cases hg : g ≤ 0
  · simp only [hg, if_true, change, Int.zero_mul, Int.mul_zero, Int.one_mul]
    apply Int.mul_nonneg hn
    have h1 := Int.mul_nonneg hn (show 0 ≤ c by omega)
    have h2 := Int.mul_nonpos_of_nonneg_of_nonpos (show 0 ≤ b.den by omega) (show g + g ≤ 0 by omega)
    omega
  · simp only [hg, if_false]
    by_cases hgc : c ≤ g
    · simp only [hgc, if_true, change, Int.one_mul]
      have hgap : 0 ≤ b.den - b.num := by omega
      have hpos := Int.mul_nonneg hgap (Int.add_nonneg
        (Int.mul_nonneg (show 0 ≤ (g - c) + (g - c) by omega) (show 0 ≤ b.den by omega))
        (Int.mul_nonneg (show 0 ≤ c by omega) hgap))
      have hid : b.num * (b.num * c - b.den * (g + g)) - b.den * b.den * (c - (g + g)) =
          (b.den - b.num) * (((g - c) + (g - c)) * b.den + c * (b.den - b.num)) := by poly
      omega
    · simp only [hgc, if_false, change]
      have hpos := Int.mul_nonneg (show 0 ≤ c by omega) (square_nonneg (c*b.num-g*b.den))
      have hid :
          c * c * (b.num * (b.num * c - b.den * (g + g))) -
            b.den * b.den * (g * (g * c - c * (g + g))) =
          c * ((c*b.num-g*b.den) * (c*b.num-g*b.den)) := by poly
      omega

theorem energy_nonincrease (nodes : List Nat) (rows : List Row) (x d : Field) (a : Step)
    (h : Safe (gain nodes rows x d) (curvature nodes rows d) a) :
    energy nodes rows (advance x d a) a.den ≤ a.den * a.den * energy nodes rows x 1 := by
  rw [energy_identity]
  obtain ⟨_, hn, _, hgain⟩ := h
  rcases hgain with hz | hbound
  · simp [hz]
  · have hterm := Int.mul_nonpos_of_nonneg_of_nonpos hn
        (show a.num * curvature nodes rows d - a.den * (gain nodes rows x d + gain nodes rows x d) ≤ 0 by omega)
    omega

theorem committed_energy_nonincrease (nodes : List Nat) (rows : List Row) (x cropDelta : Field)
    (owned free : Nat → Bool) :
    let d := committed owned free cropDelta
    let a := localStep (gain nodes rows x d) (curvature nodes rows d)
    energy nodes rows (advance x d a) a.den ≤ a.den * a.den * energy nodes rows x 1 :=
  energy_nonincrease _ _ _ _ _ (localStep_safe _ _)

theorem coarse_energy_nonincrease (nodes coarseNodes : List Nat) (rows : List Row) (x e : Field)
    (free : Nat → Bool) (p : Nat → Nat → Int) :
    let d := prolonged coarseNodes free p e
    let a := coarseStep (gain nodes rows x d) (curvature nodes rows d)
    energy nodes rows (advance x d a) a.den ≤ a.den * a.den * energy nodes rows x 1 :=
  energy_nonincrease _ _ _ _ _ (coarseStep_safe _ _)

def addField (u v : Field) : Field := fun i => u i + v i

theorem response_add (nodes : List Nat) (r : Row) (u v : Field) :
    response nodes r (addField u v) = response nodes r u + response nodes r v := by
  have h : addField u v = advance u v ⟨1, 1⟩ := by funext i; simp [advance, addField]
  rw [h, response_advance]
  simp

theorem residual_add (nodes : List Nat) (r : Row) (x d : Field) :
    residual nodes r (addField x d) 1 = residual nodes r x 1 - response nodes r d := by
  simp only [residual, response_add]
  omega

/-- The residual on free nodes is the transpose of the row matrix applied to
weighted observation residuals. A committed direction vanishes on fixed nodes. -/
def transposeRows (rows : List Row) (b : Row → Int) : Field :=
  fun i => total rows fun r => (r.weight : Int) * (b r * r.coeff i)

def nodeResidual (nodes : List Nat) (rows : List Row) (x : Field) : Field :=
  transposeRows rows fun r => residual nodes r x 1

def normalApply (nodes : List Nat) (rows : List Row) (d : Field) : Field :=
  transposeRows rows fun r => response nodes r d

def dot (nodes : List Nat) (x y : Field) : Int := total nodes fun i => x i * y i

theorem dot_transposeRows (nodes : List Nat) (rows : List Row) (b : Row → Int) (d : Field) :
    dot nodes (transposeRows rows b) d = total rows fun r => (r.weight : Int) * (b r * response nodes r d) := by
  calc
    _ = total nodes (fun i => total rows (fun r => ((r.weight : Int) * (b r * r.coeff i)) * d i)) := by
      apply congrArg (total nodes)
      funext i
      exact (total_scale_right rows _ (d i)).symm
    _ = total rows (fun r => total nodes (fun i => ((r.weight : Int) * (b r * r.coeff i)) * d i)) :=
      total_swap _ _ _
    _ = _ := by
      apply congrArg (total rows)
      funext r
      simp only [response, ← total_scale]
      apply congrArg (total nodes)
      funext i
      poly

theorem gain_from_residual (nodes : List Nat) (rows : List Row) (x d : Field) :
    dot nodes (nodeResidual nodes rows x) d = gain nodes rows x d :=
  dot_transposeRows nodes rows _ d

theorem curvature_from_normal (nodes : List Nat) (rows : List Row) (d : Field) :
    dot nodes (normalApply nodes rows d) d = curvature nodes rows d :=
  dot_transposeRows nodes rows _ d

theorem residual_difference (nodes : List Nat) (rows : List Row) (x d : Field) (i : Nat) :
    nodeResidual nodes rows x i - nodeResidual nodes rows (addField x d) i = normalApply nodes rows d i := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    simp only [nodeResidual, normalApply, transposeRows, total_cons, residual_add] at ih ⊢
    have term (w z v k : Int) : w * (z * k) - w * ((z-v)*k) = w*(v*k) := by poly
    have h := term (r.weight : Int) (residual nodes r x 1) (response nodes r d) (r.coeff i)
    omega

/-- These are the two residual evaluations used by the local line search. -/
theorem curvature_from_residuals (nodes : List Nat) (rows : List Row) (x d : Field) :
    dot nodes (fun i => nodeResidual nodes rows x i - nodeResidual nodes rows (addField x d) i) d =
      curvature nodes rows d := by
  simpa only [residual_difference] using curvature_from_normal nodes rows d

/-- The change for any delivered increment is determined by the two endpoint residuals.
Here d is the difference of the decoded fields on a common integer scale. -/
theorem decoded_energy_difference (nodes : List Nat) (rows : List Row) (x d : Field) :
    energy nodes rows (addField x d) 1 - energy nodes rows x 1 =
      -(dot nodes (nodeResidual nodes rows x) d +
        dot nodes (nodeResidual nodes rows (addField x d)) d) := by
  rw [gain_from_residual, gain_from_residual]
  induction rows with
  | nil => simp [energy, gain, total]
  | cons r rs ih =>
    simp only [energy, gain, total_cons, residual_add] at ih ⊢
    have row_identity (w z t : Int) :
        w * ((z-t)*(z-t)) - w*(z*z) = -(w*(z*t) + w*((z-t)*t)) := by poly
    have hr := row_identity (r.weight : Int) (residual nodes r x 1) (response nodes r d)
    omega

def restricted (nodes : List Nat) (free : Nat → Bool) (p : Nat → Nat → Int) (y : Field) : Field :=
  fun j => total nodes fun i => (if free i then p i j else 0) * y i

theorem prolonged_at (coarseNodes : List Nat) (free : Nat → Bool) (p : Nat → Nat → Int) (e : Field) (i : Nat) :
    prolonged coarseNodes free p e i = total coarseNodes (fun j => (if free i then p i j else 0) * e j) := by
  cases h : free i <;> simp [prolonged, h, total_zero]

theorem masked_transfer_adjoint (nodes coarseNodes : List Nat) (free : Nat → Bool)
    (p : Nat → Nat → Int) (y e : Field) :
    dot nodes y (prolonged coarseNodes free p e) = dot coarseNodes (restricted nodes free p y) e := by
  calc
    _ = total nodes (fun i => total coarseNodes (fun j => y i * ((if free i then p i j else 0) * e j))) := by
      apply congrArg (total nodes)
      funext i
      rw [prolonged_at, total_scale]
    _ = total coarseNodes (fun j => total nodes (fun i => y i * ((if free i then p i j else 0) * e j))) :=
      total_swap _ _ _
    _ = _ := by
      apply congrArg (total coarseNodes)
      funext j
      unfold restricted
      rw [← total_scale_right]
      apply congrArg (total nodes)
      funext i
      ac_rfl

/-- The fine-space coefficients are exactly the coarse solver's
`(Pᵀr)ᵀe` and `(PᵀAPe)ᵀe` for the same masked prolongator. -/
theorem coarse_line_coefficients (nodes coarseNodes : List Nat) (rows : List Row) (x e : Field)
    (free : Nat → Bool) (p : Nat → Nat → Int) :
    let d := prolonged coarseNodes free p e
    gain nodes rows x d = dot coarseNodes (restricted nodes free p (nodeResidual nodes rows x)) e ∧
    curvature nodes rows d = dot coarseNodes (restricted nodes free p (normalApply nodes rows d)) e := by
  dsimp only
  rw [← gain_from_residual, ← curvature_from_normal]
  exact ⟨masked_transfer_adjoint .., masked_transfer_adjoint ..⟩

theorem batch_row (w z u v : Int) :
    w * ((z - (u + v)) * (z - (u + v))) + w * (z*z) =
      w * ((z-u)*(z-u)) + w * ((z-v)*(z-v)) + w*(u*v) + w*(u*v) := by poly

/-- Simultaneous updates are measured at a common iterate. The extra term is
twice their weighted row coupling, even for increments on disjoint cores. -/
theorem batch_energy_identity (nodes : List Nat) (rows : List Row) (x u v : Field) :
    energy nodes rows (addField x (addField u v)) 1 + energy nodes rows x 1 =
      energy nodes rows (addField x u) 1 + energy nodes rows (addField x v) 1 +
        coupling nodes rows u v + coupling nodes rows u v := by
  induction rows with
  | nil => simp [energy, coupling, total]
  | cons r rs ih =>
    simp only [energy, coupling, total_cons, residual_add, response_add] at ih ⊢
    have hr := batch_row (r.weight : Int) (residual nodes r x 1) (response nodes r u) (response nodes r v)
    omega

theorem batch_energy_nonincrease (nodes : List Nat) (rows : List Row) (x u v : Field)
    (hu : energy nodes rows (addField x u) 1 ≤ energy nodes rows x 1)
    (hv : energy nodes rows (addField x v) 1 ≤ energy nodes rows x 1)
    (huv : coupling nodes rows u v ≤ 0) :
    energy nodes rows (addField x (addField u v)) 1 ≤ energy nodes rows x 1 := by
  have h := batch_energy_identity nodes rows x u v
  omega

theorem coupling_zero_of_separate_rows (nodes : List Nat) (rows : List Row) (u v : Field)
    (h : ∀ r ∈ rows, response nodes r u = 0 ∨ response nodes r v = 0) :
    coupling nodes rows u v = 0 := by
  induction rows with
  | nil => rfl
  | cons r rs ih =>
    have tail := ih (fun s hs => h s (List.mem_cons_of_mem _ hs))
    change (r.weight : Int) * (response nodes r u * response nodes r v) + coupling nodes rs u v = 0
    rcases h r (by simp) with hz | hz <;> simp [hz, tail]

/-- A single difference row couples two disjoint cores. The actual local rule
accepts both full updates from the shared start. Energy drops 4 → 1 for each
in isolation and rises 4 → 16 when both are committed simultaneously. -/
theorem disjoint_core_batch_can_increase :
    let nodes := [0, 1]
    let rows : List Row := [⟨1, fun i => if i = 0 then 1 else -1, 2⟩]
    let x : Field := fun _ => 0
    let free := fun _ : Nat => true
    let u := committed (fun i => i == 0) free (fun _ => 3)
    let v := committed (fun i => i == 1) free (fun _ => -3)
    localStep (gain nodes rows x u) (curvature nodes rows u) = ⟨1, 1⟩ ∧
    localStep (gain nodes rows x v) (curvature nodes rows v) = ⟨1, 1⟩ ∧
    energy nodes rows x 1 = 4 ∧ energy nodes rows (addField x u) 1 = 1 ∧
    energy nodes rows (addField x v) 1 = 1 ∧ energy nodes rows (addField x (addField u v)) 1 = 16 := by
  decide

end WindingPilot.Energy
