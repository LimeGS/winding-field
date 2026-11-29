"""Kernel-checked composition of exact sparse quadratic output certificates."""

import json
import math
import os
import subprocess
from itertools import chain

from certificate_inputs import ieee_rational, node, rational, sha256, unique_keys


def canonical_rows(spec, source, size):
    """Read every declared row, including constant and zero-weight rows."""

    def streamed():
        if source is not None:
            with source.open("rb") as stream:
                for line in stream:
                    yield json.loads(line, object_pairs_hook=unique_keys)

    for row in chain(spec.get("observations", ()), streamed()):
        if set(row) != {"terms", "weight", "target"}:
            raise ValueError("owner certificates require independent affine observations")
        weight = rational(row["weight"])
        if weight < 0:
            raise ValueError("negative observation weight")
        terms = {}
        for i, value in row["terms"]:
            i = node(i, size)
            terms[i] = terms.get(i, 0) + rational(value)
        yield [(i, c) for i, c in sorted(terms.items()) if c], rational(row["target"]), weight


def write_list(stream, items):
    stream.write("[")
    for i, item in enumerate(items):
        if i:
            stream.write(", ")
        stream.write(str(item))
    stream.write("]")


def write_model(path, spec, field, source):
    """Translate the frozen original inputs once, independently of ownership."""
    if field.dtype.kind != "f" or field.dtype.itemsize not in (4, 8):
        raise ValueError("candidate must be a matching FP32 or FP64 NPY")
    size = field.size
    anchors = {}
    for i, value in spec["anchors"]:
        i = node(i, size)
        if i in anchors:
            raise ValueError("duplicate hard anchor")
        anchors[i] = rational(value)
    anchor_den = math.lcm(*(v.denominator for v in anchors.values()))
    field_den = 1
    for value in field.flat:
        # Every finite IEEE value has a power-of-two denominator.
        field_den = max(field_den, ieee_rational(value).denominator)
    scale = weight_scale = 1
    useful = False
    for terms, target, weight in canonical_rows(spec, source, size):
        scale = math.lcm(scale, target.denominator, *(c.denominator for _, c in terms))
        weight_scale = math.lcm(weight_scale, weight.denominator)
        useful |= bool(terms and weight)
    if not useful and len(anchors) != size:
        raise ValueError("unconstrained volume without positive observations")

    def scaled_rows():
        for terms, target, weight in canonical_rows(spec, source, size):
            pairs = ", ".join(f"({i}, {int(c * scale)})" for i, c in terms)
            yield f"⟨{int(weight * weight_scale)}, [{pairs}], {int(target * scale)}⟩"

    def write_values(out, lo, hi):
        if hi - lo <= 16:

            def entries():
                for i in range(lo, hi):
                    x = int(ieee_rational(field.flat[i]) * field_den)
                    anchor = f"some ({int(anchors[i] * anchor_den)})" if i in anchors else "none"
                    yield f"({x}, {anchor})"

            out.write("(.leaf ")
            write_list(out, entries())
        else:
            mid = (lo + hi) // 2
            out.write(f"(.split {mid - lo} ")
            write_values(out, lo, mid)
            out.write(" ")
            write_values(out, mid, hi)
        out.write(")")

    with path.open("w", encoding="utf-8") as out:
        out.write(
            "import WindingPilot.Owned\nimport WindingPilot.FieldValues\nopen WindingPilot.Optimality WindingPilot.Owned\n"
        )
        out.write("namespace CertifiedField\nset_option maxRecDepth 100000\nset_option maxHeartbeats 0\n")
        out.write(f"def nodeCount : Nat := {size}\n")
        out.write("def rows : List SparseRow := ")
        write_list(out, scaled_rows())
        out.write("\ndef values : FieldValues := ")
        write_values(out, 0, size)
        out.write("\ntheorem valueCount : values.checkedSize = some nodeCount := by decide\n")
        out.write(
            "theorem lookup_flat : values.flatten.length = nodeCount ∧ "
            "∀ i, values.entry i = values.flatten[i]?.getD (0, none) :=\n"
            "  fieldValues_lookup values nodeCount valueCount\n"
        )
        out.write("def free (i : Nat) := (values.entry i).2.isNone\n")
        out.write(f"def anchors : QField := ⟨fun i => (values.entry i).2.getD 0, {anchor_den}, by decide⟩\n")
        out.write(f"def x : QField := ⟨fun i => (values.entry i).1, {field_den}, by decide⟩\n")
        out.write("theorem closed : (rows.all fun r => r.terms.all fun t => decide (t.1 < nodeCount)) = true")
        out.write(" := by decide\nend CertifiedField\n")


def owner_ranges(size, block_nodes):
    for lo in range(0, size, block_nodes):
        yield lo, min(lo + block_nodes, size)


def write_composition(path, modules):
    with path.open("w", encoding="utf-8") as out:
        out.write("import FieldModel\n")
        for module in modules:
            out.write(f"import owners.{module}\n")
        out.write("open WindingPilot.Owned WindingPilot.Optimality CertifiedField\n")
        out.write("set_option maxRecDepth 100000\nset_option maxHeartbeats 0\n")
        out.write("def partition : List (List Nat) := ")
        write_list(out, (f"{m}.nodes" for m in modules))
        out.write("\ndef p := sparseProblem nodeCount rows free anchors\n")
        out.write(
            "theorem certified_global_minimum : Feasible p x ∧ ∀ y : QField, Feasible p y →\n"
            "    ((y.den : Int) * y.den) * objectiveNumerator p x ≤ "
            "((x.den : Int) * x.den) * objectiveNumerator p y := by\n"
            "  apply checkOwners_sound nodeCount rows free anchors x partition closed\n"
            "  · decide\n"
            "  · simp only [partition, List.all_cons, List.all_nil, Bool.and_self"
        )
        for module in modules:
            out.write(f", {module}.checked")
        out.write("]\n")


def certify_owners(spec, field, work, block_nodes, source, project, receipt):
    """Publish sources only after the kernel accepts the concrete global theorem."""
    owners = work / "owners"
    owners.mkdir()
    model = work / "FieldModel.lean"
    write_model(model, spec, field, source)
    env = os.environ.copy()
    env["LEAN_PATH"] = os.pathsep.join(filter(None, [str(work), env.get("LEAN_PATH")]))

    def check(path, compile_module=False):
        args = ["lake", "env", "lean", "-DwarningAsError=true", f"--root={work}"]
        if compile_module:
            args.extend(["-o", str(path.with_suffix(".olean"))])
        return subprocess.run([*args, str(path)], env=env, cwd=project, capture_output=True, text=True)

    run = check(model, compile_module=True)
    if run.returncode:
        return run, []
    modules = []
    inventory = work / "owners.jsonl"
    artifacts = [("FieldModel.lean", model), ("owners.jsonl", inventory)]
    if source is not None:
        artifacts.append(("observations.jsonl", source))
    with inventory.open("w") as listing:
        for lo, hi in owner_ranges(field.size, block_nodes):
            module = f"Owner{lo:016d}"
            owner = owners / f"{module}.lean"
            owner.write_text(
                "import FieldModel\nopen WindingPilot.Owned CertifiedField\n"
                "set_option maxRecDepth 100000\nset_option maxHeartbeats 0\n"
                f"namespace {module}\ndef nodes := List.range' {lo} {hi - lo}\n"
                "theorem checked : checkOwner rows free anchors x nodes = true := by decide\n"
                f"end {module}\n",
                encoding="utf-8",
            )
            run = check(owner, compile_module=True)
            if run.returncode:
                receipt["failed_owner"] = [lo, hi]
                break
            modules.append(module)
            name = f"owners/{owner.name}"
            listing.write(json.dumps({"lo": lo, "hi": hi, "proof": name, "sha256": sha256(owner)}) + "\n")
            artifacts.append((name, owner))
    receipt.update(owner_count=len(modules), block_nodes=block_nodes, proof_sha256=sha256(inventory))
    if run.returncode == 0:
        composition = work / "GlobalMinimum.lean"
        write_composition(composition, modules)
        run = check(composition)
        receipt.update(model_sha256=sha256(model), composition_sha256=sha256(composition))
        artifacts.append(("GlobalMinimum.lean", composition))
    return run, artifacts


def frozen_rows(declaration, parent, work):
    """Copy and hash the NDJSON observation stream before assigning rows."""
    import shutil

    if not isinstance(declaration, dict) or set(declaration) != {"path", "sha256"}:
        raise ValueError("row stream must declare path and digest")
    staged = work / "observations.jsonl"
    shutil.copyfile(parent / declaration["path"], staged)
    if sha256(staged) != declaration["sha256"]:
        raise ValueError("row stream digest differs from specification")
    return staged
