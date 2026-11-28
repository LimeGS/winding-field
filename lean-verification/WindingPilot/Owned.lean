import WindingPilot.Optimality

namespace WindingPilot.Owned

open WindingPilot.Optimality

/-- Composition for independently checked owner partitions. The restriction
preserves feasibility and stationarity on each owned coordinate. Its row
completeness and exterior-value equality are required explicitly. -/
theorem minimum_of_owned (p : Problem) (x : QField) (owners : List (List Nat))
    (coverage : owners.flatten.Perm p.nodes)
    (fixed : ∀ owner ∈ owners, ∀ i ∈ owner, p.free i = false →
      x.num i * (p.anchors.den : Int) = p.anchors.num i * (x.den : Int))
    (free : ∀ owner ∈ owners, ∀ i ∈ owner, p.free i = true → normalEntry p x i = 0) :
    Feasible p x ∧ ∀ y : QField, Feasible p y →
      ((y.den : Int)*y.den) * objectiveNumerator p x ≤ ((x.den : Int)*x.den) * objectiveNumerator p y := by
  have member (i : Nat) (hi : i ∈ p.nodes) : ∃ owner ∈ owners, i ∈ owner :=
    List.mem_flatten.mp (coverage.mem_iff.mpr hi)
  have hx : Feasible p x := by
    intro i hi h
    obtain ⟨owner, howner, hc⟩ := member i hi
    exact fixed owner howner i hc h
  refine ⟨hx, stationary_global_minimum p x hx ?_⟩
  intro i hi h
  obtain ⟨owner, howner, hc⟩ := member i hi
  exact free owner howner i hc h

end WindingPilot.Owned
