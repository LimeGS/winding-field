# Migration

## From `winding-field-experiments`

The Python distribution was renamed from `winding-field-experiments` to
**`winding-field`**. The rename kept the Python import names. See the
[changelog](../CHANGELOG.md) for subsequent API and numerical changes.

- Use a fresh environment: the old and new distributions own the same module files
  and must not be installed together.
- Keep the original environment for saved runs whose runtime identity is pinned.
- The `winding-field` command comes from the separate
  [`winding-field-cli`](https://github.com/LimeGS/winding-field-cli) package.

<a id="upgrading-to-200"></a>

## Moving from 1.x to the 2.0 series

The published `v2.0.0b1` prerelease predates the saved-field verifier. To use
that verifier, install a wheel or source distribution built from a revision
that includes it. The beta tag and the certification merge both report version
`2.0.0b1`, so record the commit
and artifact SHA-256 when identifying an installed build. See the
[installation instructions](../lean-verification/README.md#installed-verifier).

Five research helpers were removed. The [1.7.0 sources](https://github.com/LimeGS/winding-field/tree/v1.7.0/src)
preserve their original interfaces.

| Removed | Replacement |
|---|---|
| `common.sample_pairs`, `common.calib_gap` | none |
| `physical_grid.offset_correction` | Compute `d = np.asarray(a) - np.asarray(b)`, then select `d[np.isfinite(d)]`. Raise `ValueError("empty overlap")` if empty, otherwise return the median as a float. |
| `paris_solve.working_shape` | `physical_grid.grid_shape(lo_xyz, hi_xyz, np.broadcast_to(spacing, (3,)))` preserves scalar or XYZ spacing. |
| `paris_solve.load_pairs` | `records, collections, exclusions = paris_pair_check.load_pair_records(path, zlo, zhi, max_dw=max_dw)`. The old interface returned just a list of `(a_xyz, b_xyz, dw, collection_id)` tuples and the collections. Read those named fields from each record and convert the endpoints to arrays if needed. |

## Stored fibre constraints and the field level

If an older constraint archive supplies the only evidence for the field level,
tiny nonzero row sums can make the gauge ambiguous. An earlier run could have
fixed node zero in that case. The solver now reports an error. For observations
intended to be purely relative, regenerate the rows from the original fibre
coordinates with the current pair or consensus constructor. The resulting
constraint digest can change. If the absolute observation was intentional,
check its conditioning and units or supply an independently justified anchor.

## Resuming a block checkpoint

Use the original pinned revision and runtime to preserve an in-flight run
across solver changes. The current solver checks the stored run identity before
advancing. Changes to the boundary/gauge policy, numerical solver options or
checkpoint revisions can make a run incompatible, including some runs that
used Jacobi. The requested sweep count is part of that identity.
Pass the original budget on resume. Cache sizes and worker counts can change
within the supported execution mode.

For two-level block solves, keep the original `coarse_direct_limit` when
reproducing a run. This threshold is absent from the checkpoint identity.
Its default fell from 200,000 to 20,000 active coarse unknowns. At or below
the threshold the solver uses sparse LU. Above it the solver uses
AMG-preconditioned CG, targeting a relative residual of `1e-8` with a
500-iteration budget. If the original run used the older default, pass
`coarse_direct_limit=200_000` to preserve that choice on resume.

Start a fresh run when upgrading a checkpoint made before the
exterior-constraint fix if constraints are present and a solve crop leaves
part of the domain outside it. The checkpoint identity also changed for runs
affected by the decoded-core energy guard. On resuming an otherwise compatible
legacy checkpoint with committed chunks and no exact-anchor tracking flag,
the solver compares stored anchors with the prescribed values. A rounded
stored anchor is rejected. Keep the old checkpoint and its source revision if you need to
reproduce the previous run. See the
[compatibility history](../CHANGELOG.md#unreleased) and the
[block solver](../src/block_solver.py).
