import WindingPilot.DualBound

namespace WindingPilot.Arrival

open WindingPilot.Galerkin (total total_cons total_scale)
open WindingPilot.Optimality (QField)
open WindingPilot.DualBound (Budget)

/-- Positive stencil slots, with coefficients and travel cost over a common denominator. -/
structure Ray where
  den : Nat
  cost : Nat
  slots : List (Nat × Nat)

structure Domain where
  size : Nat
  seed : Nat → Bool
  rays : Nat → List Ray

def weighted (r : Ray) (f : Nat → Int) : Int :=
  total r.slots fun s => (s.2 : Int) * f s.1

def rhs (r : Ray) (scale : Nat) (f : Nat → Int) : Int :=
  (r.cost : Int) * scale + weighted r f

/-- Value of a finite ray tree terminating at prescribed zero seeds. The same
positive scale can encode every rational cost in any one finite tree. -/
inductive Derives (p : Domain) (scale : Nat) : Nat → Nat → Int → Prop
  | seed (h : p.seed i = true) : Derives p scale depth i 0
  | ray (unseeded : p.seed i = false) (step : r ∈ p.rays i) (children : ∀ s ∈ r.slots, Derives p scale depth s.1 (v s.1))
      (value : (r.den : Int) * u = rhs r scale v) :
      Derives p scale (depth + 1) i u

def rayOK (p : Domain) (r : Ray) : Bool :=
  decide (0 < r.den ∧ 0 < r.cost ∧ r.slots ≠ []) &&
    r.slots.all (fun s => decide (s.1 < p.size ∧ 0 < s.2))

def ready (known : Nat → Bool) (r : Ray) : Bool :=
  r.slots.all (fun s => known s.1)

def localCheck (p : Domain) (known : Nat → Bool) (rank : Nat → Nat) (x : QField) (i : Nat) : Bool :=
  (p.rays i).all (rayOK p) &&
  (if p.seed i then known i && (x.num i == 0)
   else if known i then
     (p.rays i).all (fun r =>
       !ready known r || decide ((r.den : Int) * x.num i ≤ rhs r x.den x.num)) &&
     (p.rays i).any (fun r =>
       r.slots.all (fun s => known s.1 && decide (rank s.1 < rank i)) &&
       ((r.den : Int) * x.num i == rhs r x.den x.num))
   else !(p.rays i).any (ready known))

def check (p : Domain) (known : Nat → Bool) (rank : Nat → Nat)
    (x candidate : QField) (limit : Budget) : Bool :=
  decide (0 < p.size) && (List.range p.size).all fun i =>
    localCheck p known rank x i &&
    (!known i || decide ((x.num i * (candidate.den : Int) -
      candidate.num i * (x.den : Int)).natAbs * limit.den ≤ limit.num * x.den * candidate.den))

theorem weighted_mono (slots : List (Nat × Nat)) (f g : Nat → Int)
    (h : ∀ s ∈ slots, f s.1 ≤ g s.1) :
    total slots (fun s => (s.2 : Int) * f s.1) ≤ total slots (fun s => (s.2 : Int) * g s.1) := by
  induction slots with
  | nil => simp
  | cons s rest ih =>
    exact Int.add_le_add (Int.mul_le_mul_of_nonneg_left (h s (by simp)) (Int.ofNat_zero_le _))
      (ih (fun t ht => h t (by simp [ht])))

theorem cross_rhs (r : Ray) (d k : Nat) (f g : Nat → Int)
    (h : ∀ s ∈ r.slots, (k : Int) * f s.1 ≤ (d : Int) * g s.1) :
    (k : Int) * rhs r d f ≤ (d : Int) * rhs r k g := by
  unfold rhs weighted
  simp only [Int.mul_add]
  rw [← total_scale, ← total_scale]
  have hc : (k : Int) * ((r.cost : Int) * d) = (d : Int) * ((r.cost : Int) * k) := by ac_rfl
  rw [hc]
  apply Int.add_le_add_left
  simpa only [Int.mul_assoc, Int.mul_left_comm (k : Int), Int.mul_left_comm (d : Int)] using
    weighted_mono r.slots (fun i => (k : Int) * f i) (fun i => (d : Int) * g i) h

theorem lower (p : Domain) (known : Nat → Bool) (rank : Nat → Nat) (x : QField)
    (ok : ∀ i < p.size, localCheck p known rank x i = true)
    (inside : i < p.size) (tree : Derives p k depth i v) :
    known i = true ∧ (k : Int) * x.num i ≤ (x.den : Int) * v := by
  induction tree with
  | @seed i depth hs =>
    have atNode := ok i inside
    simp [localCheck, hs, Bool.and_eq_true] at atNode
    simp [atNode.2.1, atNode.2.2]
  | @ray i r depth vchild v unseeded step children eq ih =>
    have atNode := ok i inside
    unfold localCheck at atNode
    rw [Bool.and_eq_true] at atNode
    have rValid := List.all_eq_true.mp atNode.1 r step
    unfold rayOK at rValid
    rw [Bool.and_eq_true] at rValid
    have inRay : ∀ s ∈ r.slots, s.1 < p.size := by
      intro s hs
      exact (of_decide_eq_true (List.all_eq_true.mp rValid.2 s hs) :
        s.1 < p.size ∧ 0 < s.2).1
    have allChildren (s) (hs : s ∈ r.slots) := ih s hs (inRay s hs)
    have hr : ready known r = true := List.all_eq_true.mpr (fun s hs => (allChildren s hs).1)
    have knownHere : known i = true := by
      cases hk : known i
      · have noRay : (p.rays i).any (ready known) = false := by simpa [unseeded, hk] using atNode.2
        have someRay : (p.rays i).any (ready known) = true := List.any_eq_true.mpr ⟨r, step, hr⟩
        simp [someRay] at noRay
      · rfl
    have h := atNode.2
    simp [unseeded, knownHere, Bool.and_eq_true] at h
    have lo : (r.den : Int) * x.num i ≤ rhs r x.den x.num := by
      exact (h.1 r step).resolve_left (by simp [hr])
    have cmp := Int.le_trans (Int.mul_le_mul_of_nonneg_left lo (Int.ofNat_zero_le k))
      (cross_rhs r x.den k x.num vchild (fun s ht => (allChildren s ht).2))
    rw [← eq, Int.mul_left_comm (k : Int), Int.mul_left_comm (x.den : Int)] at cmp
    exact ⟨knownHere, Int.le_of_mul_le_mul_left cmp
      (Int.ofNat_lt.mpr (of_decide_eq_true rValid.1 :
        0 < r.den ∧ 0 < r.cost ∧ r.slots ≠ []).1)⟩

/-- A ranked minimizing choice at each finite node constructs a finite tree. -/
theorem chosen (p : Domain) (known : Nat → Bool) (rank : Nat → Nat) (x : QField)
    (ok : ∀ i < p.size, localCheck p known rank x i = true) (bound : rank i ≤ depth)
    (inside : i < p.size) (available : known i = true) :
    Derives p x.den depth i (x.num i) := by
  induction depth generalizing i with
  | zero =>
    have h := ok i inside
    cases hs : p.seed i
    · have no : ∃ r, r ∈ p.rays i ∧
          (∀ a b, (a,b) ∈ r.slots → known a = true ∧ rank a < rank i) := by
        simp [localCheck, hs, available, Bool.and_eq_true] at h
        obtain ⟨r, hr, hc, _⟩ := h.2.2
        exact ⟨r, hr, hc⟩
      obtain ⟨r, hr, children⟩ := no
      unfold localCheck at h
      rw [Bool.and_eq_true] at h
      have valid := List.all_eq_true.mp h.1 r hr
      unfold rayOK at valid
      rw [Bool.and_eq_true] at valid
      have nonempty := (of_decide_eq_true valid.1 :
        0 < r.den ∧ 0 < r.cost ∧ r.slots ≠ []).2.2
      cases slots : r.slots with
      | nil => contradiction
      | cons s rest =>
        have := (children s.1 s.2 (by simp [slots])).2
        omega
    · simp [localCheck, hs, Bool.and_eq_true] at h
      rw [h.2.2]
      exact Derives.seed hs
  | succ n ih =>
    have h := ok i inside
    cases hs : p.seed i
    · have raw := h
      simp [localCheck, hs, available, Bool.and_eq_true] at h
      obtain ⟨r, hr, children, eq⟩ := h.2.2
      unfold localCheck at raw
      rw [Bool.and_eq_true] at raw
      have valid := List.all_eq_true.mp raw.1 r hr
      unfold rayOK at valid
      rw [Bool.and_eq_true] at valid
      apply Derives.ray hs hr _ eq
      intro s hm
      have inRay := (of_decide_eq_true (List.all_eq_true.mp valid.2 s hm) :
        s.1 < p.size ∧ 0 < s.2).1
      exact ih (by have := (children s.1 s.2 hm).2; omega) inRay (children s.1 s.2 hm).1
    · simp [localCheck, hs, Bool.and_eq_true] at h
      rw [h.2.2]
      exact Derives.seed hs

theorem sound (p : Domain) (known : Nat → Bool) (rank : Nat → Nat)
    (x candidate : QField) (limit : Budget) (ok : check p known rank x candidate limit = true) :
    (∀ i < p.size, known i = true → Derives p x.den (rank i) i (x.num i)) ∧
    (∀ i < p.size, ∀ k depth v, Derives p k depth i v →
      known i = true ∧ (k : Int) * x.num i ≤ (x.den : Int) * v) ∧
    (∀ i < p.size, known i = true →
      (x.num i * (candidate.den : Int) - candidate.num i * (x.den : Int)).natAbs * limit.den ≤
        limit.num * x.den * candidate.den) := by
  unfold check at ok
  rw [Bool.and_eq_true] at ok
  have each (i : Nat) (hi : i < p.size) :=
    List.all_eq_true.mp ok.2 i (List.mem_range.mpr hi)
  have valid (i : Nat) (hi : i < p.size) := (by
    have h := each i hi
    rw [Bool.and_eq_true] at h
    exact h.1 : localCheck p known rank x i = true)
  refine ⟨fun i hi hk => chosen p known rank x valid (Nat.le_refl _) hi hk,
    fun i hi _ _ _ d => lower p known rank x valid hi d, ?_⟩
  intro i hi hk
  have h := each i hi
  simp [hk, Bool.and_eq_true] at h
  exact h.2

end WindingPilot.Arrival
