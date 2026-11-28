import WindingPilot.Consensus
import WindingPilot.Residual

namespace WindingPilot.Schwarz

open WindingPilot.Galerkin (Block total total_perm total_owned)

/-- Each group equation has its own positive denominator. Combining two equation
numerators by cross multiplication preserves their relative weights. The sign
accounts for the consensus implementation returning A x - b. -/
abbrev groupScale (groups : List (List Consensus.Sample)) : Int := Consensus.commonDenominator groups

theorem groupScale_pos (groups : List (List Consensus.Sample)) : 0 < groupScale groups := by
  exact_mod_cast Consensus.commonDenominator_pos groups

def combine (groups : List (List Consensus.Sample)) (independent : Int)
    (equation : List Consensus.Sample → Int) : Int :=
  match groups with
  | [] => independent
  | g :: gs => (Consensus.denominator g : Int) * combine gs independent equation -
      groupScale gs * equation g

def globalResidual (nodes : List Nat) (rows : List Residual.Row) (groups : List (List Consensus.Sample))
    (free : Nat → Bool) (field : Residual.Field) (i : Nat) : Int :=
  if free i then combine groups (Residual.globalResidual nodes rows free field i)
    (fun g => Consensus.globalEquation nodes g field i)
  else 0

def localResidual (nodes : List Nat) (rows : List Residual.Row) (groups : List (List Consensus.Sample))
    (block : Block) (free : Nat → Bool) (field : Residual.Field) (i : Nat) : Int :=
  if free i then combine groups (Residual.localResidual nodes rows block free field i)
    (fun g => Consensus.localEquation nodes block.inCrop g field field i)
  else 0

/-- A single owned equation may receive contributions from the grid, independent
pairs, and any number of consensus groups with different masses. -/
theorem local_eq_global (nodes : List Nat) (rows : List Residual.Row)
    (groups : List (List Consensus.Sample)) (block : Block) (free : Nat → Bool)
    (field : Residual.Field) (i : Nat) (member : i ∈ nodes) (inside : block.inCrop i = true) :
    localResidual nodes rows groups block free field i = globalResidual nodes rows groups free field i := by
  have sameField : Consensus.joinField block.inCrop field field = field := by
    funext j
    simp [Consensus.joinField]
  have groupEq : (fun g => Consensus.localEquation nodes block.inCrop g field field i) =
      fun g => Consensus.globalEquation nodes g field i := by
    funext g
    rw [Consensus.localEquation_eq_global _ _ _ _ _ _ inside, sameField]
  simp only [localResidual, globalResidual,
    Residual.local_eq_global nodes rows block free field i member inside, groupEq]

def assembledNormSq (nodes : List Nat) (rows : List Residual.Row) (groups : List (List Consensus.Sample))
    (blocks : List Block) (free : Nat → Bool) (field : Residual.Field) : Int :=
  total blocks fun b => total b.owned fun i => (localResidual nodes rows groups b free field i)^2

def globalNormSq (nodes : List Nat) (rows : List Residual.Row) (groups : List (List Consensus.Sample))
    (free : Nat → Bool) (field : Residual.Field) : Int :=
  total nodes fun i => (globalResidual nodes rows groups free field i)^2

theorem assembled_norm_eq_global (nodes : List Nat) (rows : List Residual.Row)
    (groups : List (List Consensus.Sample)) (blocks : List Block) (free : Nat → Bool)
    (field : Residual.Field) (partition : (blocks.flatMap Block.owned).Perm nodes)
    (crops : Residual.OwnedInCrop blocks) :
    assembledNormSq nodes rows groups blocks free field = globalNormSq nodes rows groups free field := by
  unfold assembledNormSq globalNormSq
  rw [← total_perm partition, ← total_owned]
  apply Residual.total_congr_on
  intro b hb
  apply Residual.total_congr_on
  intro i hi
  have member := partition.mem_iff.mp (List.mem_flatMap.mpr ⟨b, hb, hi⟩)
  rw [local_eq_global _ _ _ _ _ _ _ member (crops b hb i hi)]

/-- Both sides use the same positive denominator (groupScale groups)². The
physical norm at the anchor-only reference is independent of partition and sweep. -/
theorem reference_norm_partition_sweep (nodes : List Nat) (rows : List Residual.Row)
    (groups : List (List Consensus.Sample)) (blocks : List Block) (free pending : Nat → Bool)
    (prescribed stored correction : Residual.Field) (partition : (blocks.flatMap Block.owned).Perm nodes)
    (crops : Residual.OwnedInCrop blocks) :
    assembledNormSq nodes rows groups blocks free
      (Residual.reference free (Residual.physical free pending prescribed stored correction)) =
      globalNormSq nodes rows groups free (Residual.reference free prescribed) := by
  rw [Residual.reference_from_sweep, assembled_norm_eq_global _ _ _ _ _ _ partition crops]

end WindingPilot.Schwarz
