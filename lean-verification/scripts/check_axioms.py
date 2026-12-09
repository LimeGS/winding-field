"""Run Lean's transitive axiom audit, failing closed on missing/unexpected output."""

import json
import re
import subprocess
from pathlib import Path

ALLOWED = {"propext", "Classical.choice", "Quot.sound"}
MODEL_NAMESPACES = {
    "WindingPilot",
    "WindingPilot.Galerkin",
    "WindingPilot.Residual",
    "WindingPilot.Consensus",
    "WindingPilot.Energy",
    "WindingPilot.Schwarz",
    "WindingPilot.GroupedEnergy",
    "WindingPilot.Optimality",
    "WindingPilot.DualBound",
    "WindingPilot.Arrival",
    "WindingPilot.Owned",
    "WindingPilot.Robust",
    "WindingPilot.ResidualAccuracy",
    "WindingPilot.Resistance",
}
RECORD = re.compile(r"'([\w.']+)' (?:depends on axioms:\s*\[([^\]]*)\]|does not depend on any axioms)")


def parse_audit(output: str, expected: set[str]) -> dict[str, list[str]]:
    results = {}
    cursor = 0
    for match in RECORD.finditer(output):
        if output[cursor : match.start()].strip():
            raise ValueError("unrecognized audit output: " + output[cursor : match.start()])
        name, raw = match.groups()
        if name in results:
            raise ValueError("duplicate audit record: " + name)
        axioms = [item.strip() for item in raw.split(",") if item.strip()] if raw else []
        forbidden = set(axioms) - ALLOWED
        if forbidden:
            raise ValueError(f"{name}: forbidden transitive axioms {sorted(forbidden)}")
        results[name] = axioms
        cursor = match.end()
    if output[cursor:].strip():
        raise ValueError("unrecognized audit output: " + output[cursor:])
    if not expected or results.keys() != expected:
        raise ValueError(f"audit inventory mismatch: expected {sorted(expected)}, got {sorted(results)}")
    return results


def code_only(source: str) -> str:
    """Remove comments/strings left-to-right, preserving separation and newlines."""
    pieces, i = [], 0
    while i < len(source):
        end = i + 1
        if source.startswith("--", i):
            end = source.find("\n", i)
            end = len(source) if end < 0 else end
        elif source.startswith("/-", i):
            depth, end = 1, i + 2
            while depth:
                token = re.search(r"/-|-/", source[end:])
                if token is None:
                    raise ValueError("unclosed Lean comment")
                depth += 1 if token.group() == "/-" else -1
                end += token.end()
        elif source[i] == '"':
            token = re.match(r'"(?:\\.|[^"\\])*"', source[i:], re.DOTALL)
            if token is None:
                raise ValueError("unclosed Lean string")
            end = i + token.end()
        else:
            pieces.append(source[i])
            i += 1
            continue
        pieces.append(" " + "\n" * source[i:end].count("\n"))
        i = end
    return "".join(pieces)


def declared_theorems(source: str) -> set[str]:
    """Inventory the declarations in one explicit formal-model namespace per file."""
    source = code_only(source)
    if re.search(r"\bprivate\b", source):
        raise ValueError("private declarations require explicit inventory review")
    declarations = list(re.finditer(r"\b(?:theorem|lemma)\s+([A-Za-z_][\w']*)(?=\s|[({:])", source))
    if len(declarations) != len(re.findall(r"\b(?:theorem|lemma)\b", source)):
        raise ValueError("unsupported theorem declaration syntax")
    if not declarations:
        return set()
    namespaces = list(re.finditer(r"\bnamespace\s+(\S+)", source))
    ends = list(re.finditer(r"\bend\s+(WindingPilot(?:\.[\w']+)*)\b", source))
    if len(namespaces) != 1 or len(ends) != 1:
        raise ValueError("expected one WindingPilot namespace with an explicit end")
    namespace = namespaces[0].group(1)
    if namespace not in MODEL_NAMESPACES or ends[0].group(1) != namespace:
        raise ValueError("unexpected or mismatched namespace")
    if any(not namespaces[0].end() < item.start() < ends[0].start() for item in declarations):
        raise ValueError("theorem outside the supported namespace")
    return {f"{namespace}.{item.group(1)}" for item in declarations}


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    audit = root / "WindingPilot/Audit.lean"
    expected = set(re.findall(r"^#print axioms (WindingPilot(?:\.[\w']+)+)\s*$", audit.read_text(), re.MULTILINE))
    # Keep the explicit print inventory complete, including named helper theorems.
    declared = set()
    for path in (root / "WindingPilot").glob("*.lean"):
        declared.update(declared_theorems(path.read_text()))
    if not declared or declared != expected:
        raise ValueError(
            f"audit inventory differs from declarations: missing {sorted(declared - expected)}, "
            f"extra {sorted(expected - declared)}"
        )
    result = subprocess.run(
        ["lake", "env", "lean", "WindingPilot/Audit.lean"], cwd=root, text=True, capture_output=True, check=True
    )
    if result.stderr.strip():
        raise ValueError("unexpected Lean diagnostics: " + result.stderr)
    print(json.dumps(parse_audit(result.stdout, expected), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
