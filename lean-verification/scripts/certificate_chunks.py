"""Disk-indexed owner restrictions for an exact quadratic certificate."""

import json
import math
import sqlite3
from contextlib import closing
from fractions import Fraction

import numpy as np
from certificate_inputs import node, rational, sha256, unique_keys


def owner_problems(spec, field, directory, block_nodes, source=None):
    """Emit each restriction using the same frozen candidate for all exterior terms."""
    size = field.size
    anchors = {}
    for index, value in spec["anchors"]:
        index = node(index, size)
        if index in anchors:
            raise ValueError("duplicate hard anchor")
        anchors[index] = str(rational(value))

    def rows():
        yield from spec.get("observations", ())
        if source is not None:
            with source.open("rb") as stream:
                for line in stream:
                    yield json.loads(line, object_pairs_hook=unique_keys)

    with closing(sqlite3.connect(directory / "owners.sqlite")) as index:
        index.execute("CREATE TABLE rows (owner INTEGER, target TEXT, weight TEXT, terms TEXT)")
        useful = False
        for row in rows():
            if set(row) != {"terms", "weight", "target"}:
                raise ValueError("owner certificates require independent affine observations")
            weight = rational(row["weight"])
            target = rational(row["target"])
            if weight < 0:
                raise ValueError("negative observation weight")
            coefficients = {}
            for i, c in row["terms"]:
                i = node(i, size)
                coefficients[i] = coefficients.get(i, 0) + rational(c)
            coefficients = {i: c for i, c in coefficients.items() if c}
            if not weight or not coefficients:
                continue
            useful = True
            terms = json.dumps([[i, str(c)] for i, c in coefficients.items()])
            for owner in {i // block_nodes for i in coefficients}:
                index.execute("INSERT INTO rows VALUES (?, ?, ?, ?)", (owner, str(target), str(weight), terms))
        if not useful and len(anchors) != size:
            raise ValueError("unconstrained volume without positive observations")
        index.execute("CREATE INDEX row_owner ON rows (owner)")

        for owner, lo in enumerate(range(0, size, block_nodes)):
            hi = min(lo + block_nodes, size)
            observations = []
            for target, weight, terms in index.execute(
                "SELECT target, weight, terms FROM rows WHERE owner = ?", (owner,)
            ):
                shift = Fraction(target)
                owned = []
                for i, c in json.loads(terms):
                    if lo <= i < hi:
                        owned.append([i - lo, c])
                    else:
                        value = float(field.flat[i])
                        if not math.isfinite(value):
                            raise ValueError("nonfinite exterior field value")
                        shift -= Fraction(c) * Fraction.from_float(value)
                observations.append({"terms": owned, "target": str(shift), "weight": weight})
            yield (
                lo,
                hi,
                {
                    "shape_zyx": [1, 1, hi - lo],
                    "anchors": [[i - lo, anchors[i]] for i in range(lo, hi) if i in anchors],
                    "observations": observations,
                },
                np.asarray(field.flat[lo:hi]).reshape(1, 1, hi - lo),
            )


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
