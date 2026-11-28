import Lean
import WindingPilot.Core

open Lean
open WindingPilot

/-- Parsing is separate from the executable mathematical core. -/
def parseInput (j : Json) : Except String (Nat × Array (Array Bool) × List Nat) := do
  let m ← (← j.getObjVal? "m").getNat?
  let rows ← (← j.getObjVal? "eligible").getArr?
  if rows.size != m then throw "eligible must have m rows"
  let table ← rows.mapM fun row => do
    let cells ← row.getArr?
    if cells.size != m then throw "eligible must be square m by m"
    cells.mapM Json.getBool?
  let ranks ← (← (← j.getObjVal? "R").getArr?).toList.mapM Json.getNat?
  for i in [:m] do
    let mut seen := false
    for j in [i + 1:m] do
      let b := (table.getD i #[]).getD j false
      if seen && !b then throw "eligible violates row monotonicity"
      seen := seen || b
  return (m, table, ranks)

def pairJson (p : Pair) : Json := toJson [p.1, p.2]

def runInput (j : Json) : Except String Json := do
  let (m, table, ranks) ← parseInput j
  let e := fun i j => (table.getD i #[]).getD j false
  return Json.mkObj [
    ("reference", toJson ((referencePairs m e).map pairJson)),
    ("selected", toJson ((select m e ranks).map (fun p => p.elim Json.null pairJson))),
    ("starts", toJson (starts m e)),
    ("counts", toJson (counts m e)),
    ("prefixes", toJson (prefixes m e)),
    ("total", toJson (total m e))]

def main : IO UInt32 := do
  let stdin ← IO.getStdin
  let stdout ← IO.getStdout
  let stderr ← IO.getStderr
  repeat
    let line ← stdin.getLine
    if line.isEmpty then return 0
    match Json.parse line >>= runInput with
    | .ok result => stdout.putStrLn result.compress
    | .error message =>
      stderr.putStrLn s!"invalid input: {message}"
      return 2
  return 0
