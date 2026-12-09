import Lean
import WindingPilot.Schwarz
import WindingPilot.GroupedEnergy

open Lean

namespace GalerkinBridge

private structure Input where
  blocks : Array (Array Nat)
  crops : Array (Array Bool)
  free : Array Bool
  weights : Array Int
  rows : Array (Array Int)
  gridWeights : Array Int
  gridRows : Array (Array Int)
  hasGridRows : Bool
  prolongation : Array (Array Int)
  coarseSize : Nat

private def markNodes (name : String) (nodes : Array Nat) (marked : Array Bool) :
    Except String (Array Bool) := do
  let mut result := marked
  for node in nodes do
    if node ≥ result.size then throw s!"fine node {node} outside {name} domain [0,{result.size})"
    if result.getD node false then throw s!"fine node {node} occurs more than once in {name}"
    result := result.set! node true
  return result

private def checkGeometry (blocks cropNodes : Array (Array Nat)) (fineSize : Nat) :
    Except String (Array (Array Bool)) := do
  if blocks.size != cropNodes.size then throw "crops must have one entry per block"
  let mut owned := Array.replicate fineSize false
  let mut crops := #[]
  for (block, crop) in blocks.zip cropNodes do
    owned ← markNodes "blocks" block owned
    let inside ← markNodes "crop" crop (Array.replicate fineSize false)
    for node in block do
      if !(inside.getD node false) then throw s!"crop does not contain its owned fine node {node}"
    crops := crops.push inside
  if owned.contains false then throw "blocks must cover every fine node"
  return crops

private def checkWidth (name : String) (matrix : Array (Array Int)) (width : Nat) :
    Except String Unit := do
  for row in matrix do
    if row.size != width then throw s!"each row of {name} must have {width} entries"

private def checkGridHalo (blocks : Array (Array Nat)) (crops : Array (Array Bool))
    (gridRows : Array (Array Int)) : Except String Unit := do
  for (block, crop) in blocks.zip crops do
    for row in gridRows do
      let mut touches := false
      for node in block do
        if row.getD node 0 != 0 then
          touches := true
      if touches then
        for j in [:row.size] do
          if row.getD j 0 != 0 && !(crop.getD j false) then
            throw s!"crop misses stencil neighbour {j} of owned fine node (halo < 1)"

private def parseInput (j : Json) : Except String Input := do
  let blocks : Array (Array Nat) ← fromJson? (← j.getObjVal? "blocks")
  let cropNodes : Array (Array Nat) ← fromJson? (← j.getObjVal? "crops")
  let free : Array Bool ← fromJson? (← j.getObjVal? "free")
  let hasGridRows := (j.getObjVal? "grid_rows").isOk || (j.getObjVal? "grid_weights").isOk
  let (gridWeights, gridRows) ← if hasGridRows then do
      let gw : Array Int ← fromJson? (← j.getObjVal? "grid_weights")
      let gr : Array (Array Int) ← fromJson? (← j.getObjVal? "grid_rows")
      pure (gw, gr)
    else
      pure (#[], #[])
  let (weights, rows) ← if hasGridRows && !(j.getObjVal? "rows").isOk && !(j.getObjVal? "weights").isOk then
      pure (#[], #[])
    else do
      let w : Array Int ← fromJson? (← j.getObjVal? "weights")
      let r : Array (Array Int) ← fromJson? (← j.getObjVal? "rows")
      pure (w, r)
  let prolongation : Array (Array Int) ← fromJson? (← j.getObjVal? "prolongation")
  if weights.size != rows.size then throw "weights must have one entry per row"
  if gridWeights.size != gridRows.size then throw "grid_weights must have one entry per grid_row"
  if prolongation.size != free.size then throw "prolongation must have one row per fine node"
  let coarseSize := (prolongation.getD 0 #[]).size
  checkWidth "rows" rows free.size
  checkWidth "grid_rows" gridRows free.size
  checkWidth "prolongation" prolongation coarseSize
  let crops ← checkGeometry blocks cropNodes free.size
  return { blocks, crops, free, weights, rows, gridWeights, gridRows, hasGridRows, prolongation, coarseSize }

open WindingPilot.Galerkin

private def matrixJson (coarse : List Nat) (entry : Nat → Nat → Int) : Json :=
  toJson (coarse.map fun a => coarse.map fun b => entry a b)

private def vector [FromJson α] (j : Json) (key : String) (n : Nat) : Except String (Array α) := do
  let v : Array α ← fromJson? (← j.getObjVal? key)
  if v.size != n then throw s!"{key} must contain {n} entries"
  return v

private def splitGroups (j : Json) (triples : List ((Int × Array Int) × Int)) :
    Except String (List WindingPilot.Consensus.Sample × List (List WindingPilot.Consensus.Sample)) := do
  let labels : Array Int ← vector j "groups" triples.length
  if labels.any (· < -1) then throw "each group must be -1 or a nonnegative label"
  if triples.any (fun ((w, _), _) => w < 0) then throw "mixed constraints need nonnegative weights"
  let labeled := labels.toList.zip triples
  let select (key : Int) : List WindingPilot.Consensus.Sample :=
    labeled.filterMap fun (label, ((w, c), t)) =>
      if label == key then some ⟨w.toNat, fun i => c.getD i 0, t⟩ else none
  return (select (-1), ((labels.toList.filter (· ≥ 0)).eraseDups).map select)

private def evaluateContract (kind : String) (j : Json) (input : Input)
    (nodes coarse : List Nat) (blocks : List Block) : Except String Json := do
  let free := fun i => input.free.getD i false
  let p := fun i a => (input.prolongation.getD i #[]).getD a 0
  let target : Array Int ← vector j "targets" input.rows.size
  let v (key : String) : Except String (Nat → Int) := do
    let a : Array Int ← vector j key nodes.length
    return fun i => a.getD i 0
  let declared ← v "prescribed"
  let stored ← v "stored"
  let correction ← v "correction"
  let pending : Array Bool ← vector j "pending" nodes.length
  let field := WindingPilot.Residual.physical free (fun i => pending.getD i false) declared stored correction
  let triples := ((input.weights.zip input.rows).zip target).toList
  match kind with
  | "residual" =>
    let rows : List WindingPilot.Residual.Row := triples.map fun ((w, c), t) =>
      { weight := w, coeff := fun i => c.getD i 0, target := t }
    let reference := WindingPilot.Residual.reference free declared
    let rhs := WindingPilot.Residual.assembledRhs nodes rows blocks free field p
    let norm := WindingPilot.Residual.assembledNormSq nodes rows blocks free
    return Json.mkObj [
      ("field", toJson (nodes.map field)),
      ("global", toJson (nodes.map (WindingPilot.Residual.globalResidual nodes rows free field))),
      ("owned", toJson (blocks.map fun b => b.owned.map (WindingPilot.Residual.localResidual nodes rows b free field))),
      ("rhs", toJson (coarse.map rhs)), ("normSq", toJson (norm field)),
      ("referenceNormSq", toJson (norm reference))]
  | "mixed-residual" =>
    let (plain, groups) ← splitGroups j triples
    let rows : List WindingPilot.Residual.Row := plain.map fun s =>
      { weight := s.weight, coeff := s.coeff, target := s.target }
    let reference := WindingPilot.Residual.reference free declared
    let norm := WindingPilot.Schwarz.assembledNormSq nodes rows groups blocks free
    return Json.mkObj [
      ("den", toJson (WindingPilot.Schwarz.groupScale groups)), ("field", toJson (nodes.map field)),
      ("global", toJson (nodes.map (WindingPilot.Schwarz.globalResidual nodes rows groups free field))),
      ("owned", toJson (blocks.map fun b => b.owned.map
        (WindingPilot.Schwarz.localResidual nodes rows groups b free field))),
      ("normSq", toJson (norm field)), ("referenceNormSq", toJson (norm reference))]
  | "consensus" =>
    if input.weights.any (· < 0) then throw "consensus needs nonnegative weights"
    let rows : List WindingPilot.Consensus.Sample := triples.map fun ((w, c), t) =>
      ⟨w.toNat, fun i => c.getD i 0, t⟩
    return Json.mkObj [
      ("den", toJson (WindingPilot.Consensus.denominator rows)),
      ("global", toJson (nodes.map (WindingPilot.Consensus.globalEquation nodes rows field))),
      ("owned", toJson (blocks.map fun b => b.owned.map
        (WindingPilot.Consensus.localEquation nodes b.inCrop rows field field)))]
  | "energy-local" | "energy-coarse" =>
    if input.weights.any (· < 0) then throw "energy needs nonnegative weights"
    let grouped := (j.getObjVal? "groups").isOk
    let (rows, rowDen) ← if grouped then do
      let (plain, groups) ← splitGroups j triples
      let independent : List WindingPilot.Energy.Row := plain.map fun s => ⟨s.weight, s.coeff, s.target⟩
      pure (WindingPilot.GroupedEnergy.mixedRows independent groups,
        WindingPilot.Consensus.commonDenominator groups)
    else
      pure (triples.map (fun ((w, c), t) => ⟨w.toNat, fun i => c.getD i 0, t⟩), 1)
    let localPolicy := kind == "energy-local"
    let d ← if localPolicy then do
      let owner : Nat ← fromJson? (← j.getObjVal? "activeBlock")
      let some b := blocks[owner]? | throw "invalid activeBlock"
      let raw ← v "direction"
      pure (WindingPilot.Energy.committed (fun i => b.owned.contains i) free raw)
    else do
      let e : Array Int ← vector j "coarseCorrection" coarse.length
      pure (WindingPilot.Energy.prolonged coarse free p (fun i => e.getD i 0))
    let g := WindingPilot.Energy.gain nodes rows field d
    let c := WindingPilot.Energy.curvature nodes rows d
    let a := if localPolicy then WindingPilot.Energy.localStep g c else WindingPilot.Energy.coarseStep g c
    let after := WindingPilot.Energy.advance field d a
    let output := [
      ("direction", toJson (nodes.map d)), ("gain", toJson g), ("curvature", toJson c),
      ("step", toJson [a.num, a.den]), ("before", toJson (WindingPilot.Energy.energy nodes rows field 1)),
      ("afterNumerator", toJson (WindingPilot.Energy.energy nodes rows after a.den))]
    return Json.mkObj (if grouped then ("energyScale", toJson (rowDen * rowDen)) :: output else output)
  | _ => throw s!"unknown contract {kind}"

def runInput (j : Json) : Except String Json := do
  let input ← parseInput j
  let nodes := List.range input.free.size
  let coarse := List.range input.coarseSize
  let blocks : List Block := (input.blocks.zip input.crops).toList.map fun (owned, inside) =>
    { owned := owned.toList, inCrop := fun i => inside.getD i false }
  if let .ok contract := j.getObjVal? "contract" then
    if input.hasGridRows then throw "grid_rows is only supported for Galerkin matrix mode"
    let kind : String ← fromJson? contract
    if kind == "consensus-galerkin" then
      if input.weights.any (· < 0) then throw "consensus-galerkin needs nonnegative weights"
      let rows : List WindingPilot.Consensus.Sample :=
        (input.weights.zip input.rows).toList.map fun (w, c) => ⟨w.toNat, fun i => c.getD i 0, 0⟩
      let free := fun i => input.free.getD i false
      let p := fun i a => (input.prolongation.getD i #[]).getD a 0
      return Json.mkObj [
        ("den", toJson (WindingPilot.Consensus.denominator rows)),
        ("global", matrixJson coarse (WindingPilot.Consensus.globalGalerkinEntry nodes rows free p)),
        ("assembled", matrixJson coarse (WindingPilot.Consensus.assembledGalerkinEntry nodes blocks rows free p))]
    return ← evaluateContract kind j input nodes coarse blocks
  checkGridHalo input.blocks input.crops input.gridRows
  let gridStencils : List Stencil := (input.gridWeights.zip input.gridRows).toList.map fun (weight, row) =>
    { weight, coeff := fun i => row.getD i 0 }
  let stencils : List Stencil := (input.weights.zip input.rows).toList.map fun (weight, row) =>
    { weight, coeff := fun i => row.getD i 0 }
  let free := fun i => input.free.getD i false
  let p := fun i a => (input.prolongation.getD i #[]).getD a 0
  return Json.mkObj [
    ("global", matrixJson coarse (globalEntry nodes (gridStencils ++ stencils) free p)),
    ("assembled", matrixJson coarse (assembledEntry nodes blocks gridStencils stencils free p)),
    ("cropOnly", matrixJson coarse (cropAssembledEntry nodes blocks (gridStencils ++ stencils) free p))]

end GalerkinBridge

def main : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  repeat
    let line ← stdin.getLine
    if line.isEmpty then return 0
    match Json.parse line >>= GalerkinBridge.runInput with
    | .ok result => stdout.putStrLn result.compress
    | .error message =>
      stderr.putStrLn s!"invalid input: {message}"
      return 2
  return 0
