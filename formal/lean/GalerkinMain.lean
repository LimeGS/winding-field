import Lean
import WindingPilot.Galerkin

open Lean

namespace GalerkinBridge

private structure Input where
  blocks : Array (Array Nat)
  crops : Array (Array Bool)
  free : Array Bool
  weights : Array Int
  rows : Array (Array Int)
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

private def parseInput (j : Json) : Except String Input := do
  let blocks : Array (Array Nat) ← fromJson? (← j.getObjVal? "blocks")
  let cropNodes : Array (Array Nat) ← fromJson? (← j.getObjVal? "crops")
  let free : Array Bool ← fromJson? (← j.getObjVal? "free")
  let weights : Array Int ← fromJson? (← j.getObjVal? "weights")
  let rows : Array (Array Int) ← fromJson? (← j.getObjVal? "rows")
  let prolongation : Array (Array Int) ← fromJson? (← j.getObjVal? "prolongation")
  if weights.size != rows.size then throw "weights must have one entry per row"
  if prolongation.size != free.size then throw "prolongation must have one row per fine node"
  let coarseSize := (prolongation.getD 0 #[]).size
  checkWidth "rows" rows free.size
  checkWidth "prolongation" prolongation coarseSize
  let crops ← checkGeometry blocks cropNodes free.size
  return { blocks, crops, free, weights, rows, prolongation, coarseSize }

open WindingPilot.Galerkin

private def matrixJson (coarse : List Nat) (entry : Nat → Nat → Int) : Json :=
  toJson (coarse.map fun a => coarse.map fun b => entry a b)

def runInput (j : Json) : Except String Json := do
  let input ← parseInput j
  let nodes := List.range input.free.size
  let coarse := List.range input.coarseSize
  let blocks : List Block := (input.blocks.zip input.crops).toList.map fun (owned, inside) =>
    { owned := owned.toList, inCrop := fun i => inside.getD i false }
  let stencils : List Stencil := (input.weights.zip input.rows).toList.map fun (weight, row) =>
    { weight, coeff := fun i => row.getD i 0 }
  let free := fun i => input.free.getD i false
  let p := fun i a => (input.prolongation.getD i #[]).getD a 0
  return Json.mkObj [
    ("global", matrixJson coarse (globalEntry nodes stencils free p)),
    ("assembled", matrixJson coarse (assembledEntry nodes blocks stencils free p))]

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
