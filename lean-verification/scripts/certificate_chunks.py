"""Kernel-checked composition of exact sparse quadratic and resistance error certificates."""

import heapq
import json
import math
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from itertools import chain

from certificate_inputs import ieee_rational, node, rational, sha256, unique_keys


def write_split_tree(out, total, fmt_item, lo=0, hi=None):
    """Serialize an indexed sequence as a balanced leaf-16 Lean split tree."""
    if hi is None:
        hi = total
    if hi - lo <= 16:
        out.write("(.leaf ")
        write_list(out, (fmt_item(i) for i in range(lo, hi)))
    else:
        mid = (lo + hi) // 2
        out.write(f"(.split {mid - lo} ")
        write_split_tree(out, total, fmt_item, lo, mid)
        out.write(" ")
        write_split_tree(out, total, fmt_item, mid, hi)
    out.write(")")


def build_resistance_tree(size, anchors, scaled_rows):
    """Build an integer-scaled resistance spanning forest from anchors and ground rows."""
    adj = [[] for _ in range(size)]
    ground_rows = []
    edge_rows = []
    max_kappa = 1
    for row_idx, (w_int, terms_int, _t_int) in enumerate(scaled_rows):
        if w_int <= 0:
            continue
        if len(terms_int) == 1:
            u, c = terms_int[0]
            if u not in anchors and c != 0:
                kappa = w_int * c * c
                max_kappa = max(max_kappa, kappa)
                ground_rows.append((u, row_idx, kappa))
        elif len(terms_int) == 2:
            (a, c1), (b, c2) = terms_int
            if a != b and c1 != 0 and c2 == -c1:
                kappa = w_int * c1 * c1
                max_kappa = max(max_kappa, kappa)
                edge_rows.append((a, b, row_idx, kappa))
    rho_scale = (1 << 30) * max_kappa
    for a, b, row_idx, kappa in edge_rows:
        rho_e = (rho_scale + kappa - 1) // kappa
        adj[a].append((b, row_idx, rho_e))
        adj[b].append((a, row_idx, rho_e))

    steps = [None] * size
    best = [None] * size
    pq = []
    for a in sorted(anchors):
        steps[a] = (None, 0, 0, 0, 0)
        best[a] = (0, 0)
    for a in sorted(anchors):
        for w, row_idx, rho_e in adj[a]:
            if steps[w] is None:
                cand = (rho_e, 1)
                if best[w] is None or cand < best[w]:
                    best[w] = cand
                    heapq.heappush(pq, (rho_e, 1, w, a, row_idx, rho_e))
    for u, row_idx, kappa in ground_rows:
        rho_e = (rho_scale + kappa - 1) // kappa
        cand = (rho_e, 1)
        if best[u] is None or cand < best[u]:
            best[u] = cand
            heapq.heappush(pq, (rho_e, 1, u, -1, row_idx, rho_e))

    while pq:
        cum_rho, depth, u, par_raw, r_idx, step_rho = heapq.heappop(pq)
        if steps[u] is not None:
            continue
        par_u = None if par_raw < 0 else par_raw
        steps[u] = (par_u, r_idx, depth, step_rho, cum_rho)
        for w, e_row_idx, e_rho in adj[u]:
            if steps[w] is None:
                cand = (cum_rho + e_rho, depth + 1)
                prev = best[w]
                if prev is None or cand < prev:
                    best[w] = cand
                    heapq.heappush(pq, (cand[0], cand[1], w, u, e_row_idx, e_rho))

    if any(step is None for step in steps):
        raise ValueError("free node unreachable from anchors or ground observations")
    rho_max = max((step[4] for step in steps), default=0)
    return rho_scale, rho_max, steps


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


def write_resistance_model(path, spec, field, field_limit, source):
    """Translate the frozen inputs, resistance tree, and budget into Lean."""
    if field.dtype.kind != "f" or field.dtype.itemsize not in (4, 8):
        raise ValueError("candidate must be a matching FP32 or FP64 NPY")
    size = field.size
    anchors = {}
    for i, value in spec.get("anchors", ()):
        i = node(i, size)
        if i in anchors:
            raise ValueError("duplicate hard anchor")
        anchors[i] = rational(value)
    anchor_den = math.lcm(*(v.denominator for v in anchors.values()))
    x_rats = [ieee_rational(value) for value in field.flat]
    field_den = 1
    for q in x_rats:
        field_den = max(field_den, q.denominator)
    x_nums = [int(q * field_den) for q in x_rats]

    scale = weight_scale = 1
    useful = False
    for terms, target, weight in canonical_rows(spec, source, size):
        scale = math.lcm(scale, target.denominator, *(c.denominator for _, c in terms))
        weight_scale = math.lcm(weight_scale, weight.denominator)
        useful |= bool(terms and weight)
    if not useful and len(anchors) != size:
        raise ValueError("unconstrained volume without positive observations")

    scaled_rows = [
        (int(weight * weight_scale), [(i, int(c * scale)) for i, c in terms], int(target * scale))
        for terms, target, weight in canonical_rows(spec, source, size)
    ]
    rho_scale, rho_max, steps = build_resistance_tree(size, anchors, scaled_rows)

    grad = [0] * size
    for w_int, terms_int, t_int in scaled_rows:
        if not w_int or not terms_int:
            continue
        dev = sum(c * x_nums[i] for i, c in terms_int) - t_int * field_den
        flux = w_int * dev
        if flux:
            for i, c in terms_int:
                grad[i] += flux * c

    def fmt_row(idx):
        w_int, terms_int, t_int = scaled_rows[idx]
        pairs = ", ".join(f"({i}, {c})" for i, c in terms_int)
        return f"⟨{w_int}, [{pairs}], {t_int}⟩"

    def fmt_step(u):
        par, r_idx, depth, rho, cum_rho = steps[u]
        parent_str = "none" if par is None else f"some {par}"
        return f"⟨{parent_str}, {r_idx}, {depth}, {rho}, {cum_rho}⟩"

    def fmt_value(i):
        anchor = f"some ({int(anchors[i] * anchor_den)})" if i in anchors else "none"
        return f"({x_nums[i]}, {anchor})"

    with path.open("w", encoding="utf-8") as out:
        out.write(
            "import WindingPilot.Resistance\n"
            "open WindingPilot.Optimality WindingPilot.DualBound WindingPilot.Owned WindingPilot.Resistance\n"
            "namespace CertifiedField\n"
            "set_option maxRecDepth 100000\n"
            "set_option maxHeartbeats 0\n"
        )
        out.write(f"def nodeCount : Nat := {size}\n")
        out.write(f"def rowCount : Nat := {len(scaled_rows)}\n")
        out.write(f"def rhoScale : Nat := {rho_scale}\n")
        out.write(f"def rhoMax : Nat := {rho_max}\n")
        out.write("def rowTree : RowTree := ")
        write_split_tree(out, len(scaled_rows), fmt_row)
        out.write("\ntheorem rowTree_size : rowTree.checkedSize = some rowCount := by decide\n")
        out.write("def rows : List SparseRow := rowTree.flatten\n")
        out.write("theorem rowTree_flat : rowTree.flatten = rows := rfl\n")
        out.write("def stepTree : StepTree := ")
        write_split_tree(out, size, fmt_step)
        out.write("\ndef values : FieldValues := ")
        write_split_tree(out, size, fmt_value)
        out.write("\ntheorem valueCount : values.checkedSize = some nodeCount := by decide\n")
        out.write(
            "theorem lookup_flat : values.flatten.length = nodeCount ∧ "
            "∀ i, values.entry i = values.flatten[i]?.getD (0, none) :=\n"
            "  fieldValues_lookup values nodeCount valueCount\n"
        )
        out.write("def free (i : Nat) := (values.entry i).2.isNone\n")
        out.write(f"def anchors : QField := ⟨fun i => (values.entry i).2.getD 0, {anchor_den}, by decide⟩\n")
        out.write(f"def x : QField := ⟨fun i => (values.entry i).1, {field_den}, by decide⟩\n")
        out.write(f"def limit : Budget := ⟨{field_limit.numerator}, {field_limit.denominator}, by decide⟩\n")
        out.write("theorem closed : (rows.all fun r => r.terms.all fun t => decide (t.1 < nodeCount)) = true")
        out.write(" := by decide\nend CertifiedField\n")

    return anchors, steps, grad, rho_scale, rho_max


def write_resistance_composition(path, modules):
    """Compose verified owner residual/resistance certificates into a global L∞ bound."""
    with path.open("w", encoding="utf-8") as out:
        out.write("import FieldModel\n")
        for module in modules:
            out.write(f"import owners.{module}\n")
        out.write(
            "open WindingPilot.Optimality WindingPilot.DualBound WindingPilot.Owned "
            "WindingPilot.Resistance CertifiedField\n"
        )
        out.write("set_option maxRecDepth 100000\nset_option maxHeartbeats 0\n")
        out.write("def ownerSpecs : List (List Nat × Int × Nat) := ")
        write_list(out, (f"({m}.nodes, {m}.resSq, {m}.rhoSum)" for m in modules))
        out.write("\ndef p := sparseProblem nodeCount rows free anchors\n")
        out.write(
            "theorem certified_field_error_bound :\n"
            "    Feasible p x ∧\n"
            "    (∀ y₁ y₂ : QField, Feasible p y₁ → Stationary p y₁ → Feasible p y₂ → Stationary p y₂ →\n"
            "      ∀ i ∈ p.nodes, (y₁.den : Int) * y₂.num i = (y₂.den : Int) * y₁.num i) ∧\n"
            "    (∀ y : QField, Feasible p y → Stationary p y → WithinFieldBudget p x y limit) := by\n"
            "  apply checkResistanceOwners_sound nodeCount rowCount rhoScale rhoMax rows rowTree stepTree "
            "free anchors x limit ownerSpecs\n"
            "  · decide\n"
            "  · exact rowTree_size\n"
            "  · exact rowTree_flat\n"
            "  · exact closed\n"
            "  · decide\n"
            "  · simp only [ownerSpecs, List.all_cons, List.all_nil, Bool.and_true, Bool.and_self"
        )
        for module in modules:
            out.write(f", {module}.checked")
        out.write("]\n  · decide\n")


def certify_resistance_owners(spec, field, field_limit, work, block_nodes, source, project, receipt):
    """Publish sources only after the kernel accepts the composed global error bound."""
    owners = work / "owners"
    owners.mkdir()
    model = work / "FieldModel.lean"
    anchors, steps, grad, rho_scale, rho_max = write_resistance_model(model, spec, field, field_limit, source)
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
    tasks = []
    seen_modules = set()
    for idx, (lo, hi) in enumerate(owner_ranges(field.size, block_nodes)):
        res_sq = sum(grad[i] * grad[i] for i in range(lo, hi) if i < field.size and i not in anchors)
        rho_sum = sum(steps[i][4] for i in range(lo, hi) if i < field.size and i not in anchors)
        module = f"Owner{lo:016d}"
        if module in seen_modules:
            module = f"{module}_{idx}"
        seen_modules.add(module)
        owner = owners / f"{module}.lean"
        owner.write_text(
            "import FieldModel\nopen WindingPilot.Owned WindingPilot.Resistance CertifiedField\n"
            "set_option maxRecDepth 100000\nset_option maxHeartbeats 0\n"
            f"namespace {module}\ndef nodes : List Nat := List.range' {lo} {hi - lo}\n"
            f"def resSq : Int := {res_sq}\n"
            f"def rhoSum : Nat := {rho_sum}\n"
            "theorem checked :\n"
            "    (checkOwnerSteps nodeCount rowCount rhoScale rhoMax rowTree stepTree free anchors x nodes &&\n"
            "      decide (ownerResidualSq rows free x nodes = resSq) &&\n"
            "      decide (ownerRhoSum stepTree free nodes = rhoSum)) = true := by decide\n"
            f"end {module}\n",
            encoding="utf-8",
        )
        tasks.append((module, lo, hi, res_sq, rho_sum, owner))

    workers = min(max(len(tasks), 1), os.cpu_count() or 1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        runs = list(pool.map(lambda task: check(task[5], compile_module=True), tasks))

    modules = []
    inventory = work / "owners.jsonl"
    artifacts = [("FieldModel.lean", model), ("owners.jsonl", inventory)]
    if source is not None:
        artifacts.append(("observations.jsonl", source))
    with inventory.open("w") as listing:
        for (module, lo, hi, res_sq, rho_sum, owner), owner_run in zip(tasks, runs, strict=True):
            run = owner_run
            if run.returncode:
                receipt["failed_owner"] = [lo, hi]
                break
            modules.append(module)
            name = f"owners/{owner.name}"
            record = {
                "lo": lo,
                "hi": hi,
                "res_sq": str(res_sq),
                "rho_sum": rho_sum,
                "proof": name,
                "sha256": sha256(owner),
            }
            listing.write(json.dumps(record) + "\n")
            artifacts.append((name, owner))
    receipt.update(
        owner_count=len(modules),
        block_nodes=block_nodes,
        proof_sha256=sha256(inventory),
        rho_scale=str(rho_scale),
        rho_max=str(rho_max),
    )
    if run.returncode == 0:
        composition = work / "GlobalErrorBound.lean"
        write_resistance_composition(composition, modules)
        run = check(composition)
        receipt.update(model_sha256=sha256(model), composition_sha256=sha256(composition))
        artifacts.append(("GlobalErrorBound.lean", composition))
    return run, artifacts
