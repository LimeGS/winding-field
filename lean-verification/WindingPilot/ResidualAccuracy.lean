import WindingPilot.DualBound

namespace WindingPilot.ResidualAccuracy

open WindingPilot.Optimality
open WindingPilot.Galerkin (total total_scale total_cons)
open WindingPilot.Energy (Row)
open WindingPilot.DualBound (Budget checkFeasible checkFeasible_iff)

def magnitude (v : Int) : Int := max v (-v)

theorem magnitude_nonneg (v : Int) : 0 ≤ magnitude v := by
  have a : v ≤ magnitude v := Int.le_max_left _ _
  have b : -v ≤ magnitude v := Int.le_max_right _ _
  omega

theorem magnitude_of_nonneg (v : Int) (h : 0 ≤ v) : magnitude v = v :=
  Int.max_eq_left (by omega)

theorem magnitude_neg (v : Int) : magnitude (-v) = magnitude v := by
  unfold magnitude
  simp only [Int.neg_neg]
  by_cases h : v ≤ -v
  · rw [Int.max_eq_left (show v ≤ -v from h), Int.max_eq_right h]
  · rw [Int.max_eq_right (show -v ≤ v by omega), Int.max_eq_left (show -v ≤ v by omega)]

theorem magnitude_mul (k v : Int) (hk : 0 ≤ k) : magnitude (k*v) = k*magnitude v := by
  by_cases h : 0 ≤ v
  · simp [magnitude_of_nonneg v h, magnitude_of_nonneg _ (Int.mul_nonneg hk h)]
  · have h' : 0 ≤ -v := by omega
    rw [← magnitude_neg (k*v), ← Int.mul_neg, magnitude_of_nonneg _ (Int.mul_nonneg hk h'),
      ← magnitude_neg v, magnitude_of_nonneg _ h']

theorem product_upper (u v : Int) : u*v ≤ magnitude u * magnitude v := by
  unfold magnitude
  by_cases hu : 0 ≤ u <;> by_cases hv : 0 ≤ v
  · rw [Int.max_eq_left (show -u ≤ u by omega), Int.max_eq_left (show -v ≤ v by omega)]
    exact Int.le_refl _
  · rw [Int.max_eq_left (show -u ≤ u by omega), Int.max_eq_right (show v ≤ -v by omega)]
    exact Int.mul_le_mul_of_nonneg_left (by omega) hu
  · rw [Int.max_eq_right (show u ≤ -u by omega), Int.max_eq_left (show -v ≤ v by omega)]
    exact Int.mul_le_mul_of_nonneg_right (by omega) hv
  · rw [Int.max_eq_right (show u ≤ -u by omega), Int.max_eq_right (show v ≤ -v by omega)]
    simp [Int.neg_mul_neg]

theorem total_mono (xs : List α) (f g : α → Int) (h : ∀ i ∈ xs, f i ≤ g i) :
    total xs f ≤ total xs g := by
  induction xs with
  | nil => simp
  | cons x rest ih => exact Int.add_le_add (h x (by simp)) (ih (fun i hi => h i (by simp [hi])))

theorem ratio_trans (a b c u v w : Int) (hv : 0 < v)
    (ab : a*v ≤ b*u) (bc : b*w ≤ c*v) (hu : 0 ≤ u) (hw : 0 ≤ w) : a*w ≤ c*u := by
  have l := Int.mul_le_mul_of_nonneg_right ab hw
  have r := Int.mul_le_mul_of_nonneg_right bc hu
  apply Int.le_of_mul_le_mul_left _ hv
  simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] at l r ⊢
  omega

theorem max_ratio (xs : List Nat) (a w : Nat → Int) (positive : ∀ i ∈ xs, 0 < w i)
    (nonempty : xs ≠ []) :
    ∃ k ∈ xs, ∀ i ∈ xs, a i * w k ≤ a k * w i := by
  induction xs with
  | nil => contradiction
  | cons j rest ih =>
    by_cases empty : rest = []
    · subst rest
      exact ⟨j, by simp, by simp⟩
    obtain ⟨k, hk, best⟩ := ih (fun i hi => positive i (by simp [hi])) empty
    by_cases le : a j * w k ≤ a k * w j
    · refine ⟨k, by simp [hk], ?_⟩
      intro i hi
      rcases List.mem_cons.mp hi with eq | inRest
      · simpa [eq] using le
      · exact best i inRest
    · refine ⟨j, by simp, ?_⟩
      intro i hi
      rcases List.mem_cons.mp hi with eq | inRest
      · simp [eq]
      · exact ratio_trans _ _ _ _ _ _ (positive k (by simp [hk])) (best i inRest)
          (by omega) (Int.le_of_lt (positive i hi)) (Int.le_of_lt (positive j (by simp)))

def off (nodes : List Nat) (i : Nat) : List Nat := nodes.filter (· != i)

def matrix (p : Problem) (i j : Nat) : Int :=
  total p.rows fun row => (row.weight : Int) * row.coeff i * row.coeff j

def slack (p : Problem) (nodes : List Nat) (radius : Nat → Int) (i : Nat) : Int :=
  matrix p i i * radius i - total (off nodes i) fun j => magnitude (matrix p i j) * radius j

theorem max_ratio_error (nodes : List Nat) (A : Nat → Nat → Int) (radius e r : Nat → Int)
    (positive : ∀ i ∈ nodes, 0 < radius i)
    (margin : ∀ i ∈ nodes, 0 < A i i * radius i -
      total (off nodes i) (fun j => magnitude (A i j) * radius j))
    (resid : ∀ i ∈ nodes, magnitude (r i) ≤ A i i * radius i -
      total (off nodes i) (fun j => magnitude (A i j) * radius j))
    (unbind : ∀ i ∈ nodes, r i = A i i * e i + total (off nodes i) (fun j => A i j * e j)) :
    ∀ i ∈ nodes, magnitude (e i) ≤ radius i := by
  intro i hi
  obtain ⟨k, hk, best⟩ := max_ratio nodes (fun j => magnitude (e j)) radius positive (by
    intro h
    simp [h] at hi)
  let sign : Int := if 0 ≤ e k then 1 else -1
  have signed : sign * e k = magnitude (e k) := by
    by_cases h : 0 ≤ e k
    · simp [sign, h, magnitude_of_nonneg _ h]
    · simp [sign, h, magnitude, Int.max_eq_right (show e k ≤ -e k by omega)]
  have signBound (x : Int) : sign * x ≤ magnitude x := by
    by_cases h : 0 ≤ e k
    · simpa [sign, h, magnitude] using Int.le_max_left x (-x)
    · simpa [sign, h, magnitude] using Int.le_max_right x (-x)
  have signMag (x : Int) : magnitude (sign*x) = magnitude x := by
    by_cases h : 0 ≤ e k
    · simp [sign, h]
    · simp [sign, h, magnitude_neg]
  let other := total (off nodes k) fun j => magnitude (A k j) * radius j
  have side : -(radius k) * total (off nodes k) (fun j => sign * (A k j * e j)) ≤
      magnitude (e k) * other := by
    unfold other
    rw [← total_scale, ← total_scale]
    apply total_mono
    intro j hj
    have mem : j ∈ nodes := (List.mem_filter.mp hj).1
    have h := product_upper (-(sign * A k j)) (e j)
    rw [magnitude_neg, signMag] at h
    have h1 := Int.mul_le_mul_of_nonneg_left h (Int.le_of_lt (positive k hk))
    have h2 := Int.mul_le_mul_of_nonneg_left (best j mem) (magnitude_nonneg (A k j))
    calc
      -(radius k) * (sign * (A k j * e j)) =
        radius k * (-(sign * A k j) * e j) := by
          simp only [Int.neg_mul, Int.mul_neg]
          congr 1
          ac_rfl
      _ ≤ radius k * (magnitude (A k j) * magnitude (e j)) := h1
      _ = magnitude (A k j) * (magnitude (e j) * radius k) := by ac_rfl
      _ ≤ magnitude (A k j) * (magnitude (e k) * radius j) := h2
      _ = magnitude (e k) * (magnitude (A k j) * radius j) := by ac_rfl
  have signedResid : sign * r k = A k k * magnitude (e k) +
      total (off nodes k) (fun j => sign * (A k j * e j)) := by
    rw [unbind k hk, Int.mul_add, ← total_scale,
      show sign * (A k k * e k) = A k k * (sign * e k) by ac_rfl, signed]
  have combine := Int.mul_le_mul_of_nonneg_left (signBound (r k)) (Int.le_of_lt (positive k hk))
  rw [signedResid, Int.mul_add] at combine
  have fromResid := Int.mul_le_mul_of_nonneg_left (resid k hk) (Int.le_of_lt (positive k hk))
  change radius k * magnitude (r k) ≤ radius k * (A k k * radius k - other) at fromResid
  have big : (A k k * radius k - other) * magnitude (e k) ≤
      (A k k * radius k - other) * radius k := by
    simp only [Int.mul_sub, Int.neg_mul, Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] at side combine fromResid ⊢
    omega
  have kBound := Int.le_of_mul_le_mul_left big (margin k hk)
  have cross := Int.le_trans (best i hi) (Int.mul_le_mul_of_nonneg_right kBound (Int.le_of_lt (positive i hi)))
  apply Int.le_of_mul_le_mul_left _ (positive k hk)
  simpa only [Int.mul_comm] using cross

theorem off_sum (nodes : List Nat) (i : Nat) (f : Nat → Int)
    (distinct : nodes.Nodup) (member : i ∈ nodes) :
    total nodes f = f i + total (off nodes i) f := by
  induction nodes with
  | nil => simp at member
  | cons j rest ih =>
    rw [List.nodup_cons] at distinct
    by_cases e : j = i
    · subst j
      simp only [off, List.filter_cons, bne_self_eq_false, Bool.false_eq_true, ↓reduceIte, total_cons]
      congr 1
      symm
      apply congrArg (fun l => total l f)
      apply List.filter_eq_self.mpr
      intro k hk
      have ne : k ≠ i := by intro h; subst k; exact distinct.1 hk
      simp [ne]
    · have inRest : i ∈ rest := by simpa [Ne.symm e] using member
      rw [total_cons, ih distinct.2 inRest]
      have hf : off (j::rest) i = j :: off rest i := by simp [off, e]
      rw [hf, total_cons]
      omega

theorem free_sum (p : Problem) (f : Nat → Int) (zero : ∀ i ∈ p.nodes, p.free i = false → f i = 0) :
    total (p.nodes.filter p.free) f = total p.nodes f := by
  generalize e : p.nodes = nodes at zero ⊢
  clear e
  induction nodes with
  | nil => rfl
  | cons j rest ih =>
    have tail := ih (fun k hk => zero k (by simp [hk]))
    cases eq : p.free j
    · simp [List.filter_cons, eq, zero j (by simp) eq, tail]
    · simp [List.filter_cons, eq, tail]

theorem equation (p : Problem) (x y : QField) (i : Nat) (hx : Feasible p x) (hy : Feasible p y)
    (stationary : Stationary p y) (hi : i ∈ p.nodes.filter p.free)
    (distinct : p.nodes.Nodup) :
    -(y.den : Int) * normalEntry p x i =
      matrix p i i * displacement x y i +
      total (off (p.nodes.filter p.free) i) (fun j => matrix p i j * displacement x y j) := by
  rw [← off_sum _ _ (fun j => matrix p i j * displacement x y j) (distinct.filter _) hi]
  rw [free_sum p _ (fun j hj fixed => by simp [fixed_displacement_zero p x y hx hy j hj fixed])]
  unfold matrix
  have h :
    total p.nodes (fun j => total p.rows (fun r => (r.weight : Int) * r.coeff i * r.coeff j) *
      displacement x y j) =
    total p.nodes (fun j => total p.rows (fun r => ((r.weight : Int) * r.coeff i) *
      (r.coeff j * displacement x y j))) := by
    apply congrArg (total p.nodes)
    funext j
    rw [← WindingPilot.Galerkin.total_scale_right]
    apply congrArg (total p.rows)
    funext r
    ac_rfl
  rw [h, WindingPilot.Galerkin.total_swap]
  simp only [total_scale]
  change -(y.den : Int) * normalEntry p x i =
    total p.rows (fun r => (r.weight : Int) * r.coeff i * Energy.response p.nodes r (displacement x y))
  simp only [response_displacement, Int.mul_sub]
  rw [Consensus.total_sub]
  have fact (z : QField) (k : Int) :
    total p.rows (fun r => (r.weight : Int) * r.coeff i * (k * deviation p z r)) =
      k * normalEntry p z i := by
    unfold normalEntry
    rw [← total_scale]
    apply congrArg (total p.rows)
    funext r
    ac_rfl
  rw [fact, fact, stationary i (List.mem_filter.mp hi).1 (List.mem_filter.mp hi).2, Int.mul_zero, Int.zero_sub, Int.neg_mul]

theorem slack_scale (p : Problem) (nodes : List Nat) (radius : Nat → Int) (k : Int) (i : Nat) :
    slack p nodes (fun j => k * radius j) i = k * slack p nodes radius i := by
  unfold slack
  rw [Int.mul_sub, ← total_scale]
  congr 1
  · change matrix p i i * (k * radius i) = k * (matrix p i i * radius i)
    ac_rfl
  · apply congrArg (total (off nodes i))
    funext j
    change magnitude (matrix p i j) * (k * radius j) = k * (magnitude (matrix p i j) * radius j)
    ac_rfl

def check (nz ny nx : Nat) (p : Problem) (x radius : QField) (limit : Budget) : Bool :=
  coversVolume nz ny nx p && checkFeasible p x &&
  (p.nodes.filter p.free).all (fun i =>
    let gap := slack p (p.nodes.filter p.free) radius.num i
    decide (0 < radius.num i ∧ 0 < gap ∧
      (radius.den : Int) * magnitude (normalEntry p x i) ≤ (x.den : Int) * gap ∧
      (limit.den : Int) * radius.num i ≤ (limit.num : Int) * radius.den))

theorem enclosure (nz ny nx : Nat) (p : Problem) (x radius y : QField) (limit : Budget)
    (ok : check nz ny nx p x radius limit = true) (hy : Feasible p y) (stationary : Stationary p y) :
    Feasible p x ∧
    ∀ i ∈ p.nodes, magnitude (displacement x y i) * (limit.den : Int) ≤
      (limit.num : Int) * x.den * y.den := by
  unfold check at ok
  simp only [Bool.and_eq_true] at ok
  have hx := (checkFeasible_iff p x).mp ok.1.2
  have unique : p.nodes.Nodup := by
    have domain := ok.1.1
    simp only [coversVolume, Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at domain
    rw [domain.2]
    exact List.nodup_range
  let nodes := p.nodes.filter p.free
  let k := (x.den : Int) * y.den
  let bound (i : Nat) := k * radius.num i
  let e (i : Nat) := (radius.den : Int) * displacement x y i
  let r (i : Nat) := -(y.den : Int) * ((radius.den : Int) * normalEntry p x i)
  have kp : 0 < k := Int.mul_pos (Int.ofNat_lt.mpr x.pos) (Int.ofNat_lt.mpr y.pos)
  have each (i : Nat) (hi : i ∈ nodes) :=
    (of_decide_eq_true (List.all_eq_true.mp ok.2 i hi) :
      0 < radius.num i ∧ 0 < slack p nodes radius.num i ∧
      (radius.den : Int) * magnitude (normalEntry p x i) ≤ (x.den : Int) * slack p nodes radius.num i ∧
      (limit.den : Int) * radius.num i ≤ (limit.num : Int) * radius.den)
  have result := max_ratio_error nodes (matrix p) bound e r
    (fun i hi => Int.mul_pos kp (each i hi).1)
    (fun i hi => by
      change 0 < slack p nodes bound i
      unfold bound
      rw [slack_scale]
      exact Int.mul_pos kp (each i hi).2.1)
    (fun i hi => by
      change magnitude (r i) ≤ slack p nodes bound i
      unfold r bound k
      rw [Int.neg_mul, magnitude_neg, magnitude_mul _ _ (Int.ofNat_zero_le y.den),
        magnitude_mul _ _ (Int.ofNat_zero_le radius.den), slack_scale]
      have h := Int.mul_le_mul_of_nonneg_left (each i hi).2.2.1 (Int.ofNat_zero_le y.den)
      simpa only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using h)
    (fun i hi => by
      unfold r e
      have eq := congrArg (fun value => (radius.den : Int) * value) (equation p x y i hx hy stationary hi unique)
      dsimp only at eq
      rw [Int.mul_add, ← total_scale] at eq
      simpa only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] using eq)
  refine ⟨hx, ?_⟩
  intro i hi
  cases free : p.free i
  · rw [fixed_displacement_zero p x y hx hy i hi free]
    simp [magnitude, Int.mul_nonneg]
  · have member : i ∈ nodes := List.mem_filter.mpr ⟨hi, free⟩
    have a := result i member
    unfold e bound at a
    rw [magnitude_mul _ _ (Int.ofNat_zero_le radius.den)] at a
    have b := Int.mul_le_mul_of_nonneg_left a (Int.ofNat_zero_le limit.den)
    have c := Int.mul_le_mul_of_nonneg_left (each i member).2.2.2 (Int.le_of_lt kp)
    apply Int.le_of_mul_le_mul_left _ (Int.ofNat_lt.mpr radius.pos)
    unfold k at b c
    simp only [Int.mul_assoc, Int.mul_left_comm, Int.mul_comm] at b c ⊢
    omega

/-- A stationary feasible witness supplies existence. The residual comparison
itself holds for every stationary feasible comparison. -/
theorem sound (nz ny nx : Nat) (p : Problem) (x radius y : QField) (limit : Budget)
    (ok : (check nz ny nx p x radius limit && Optimality.check p y) = true) :
    Feasible p x ∧ Feasible p y ∧ Stationary p y ∧
    (∀ z : QField, Feasible p z → Stationary p z →
      ∀ i ∈ p.nodes, magnitude (displacement x z i) * (limit.den : Int) ≤
        (limit.num : Int) * x.den * z.den) := by
  rw [Bool.and_eq_true] at ok
  obtain ⟨hy, station⟩ := (check_iff p y).mp ok.2
  exact ⟨(enclosure nz ny nx p x radius y limit ok.1 hy station).1, hy, station,
    fun z hz sz => (enclosure nz ny nx p x radius z limit ok.1 hz sz).2⟩

end WindingPilot.ResidualAccuracy
