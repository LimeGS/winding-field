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
that includes it. Both sources report version `2.0.0b1`, so record the commit
and artifact SHA-256 when identifying an installed build. See the
[installation instructions](../lean-verification/README.md#installed-verifier).

Five research helpers that no module, runner or the CLI called were removed. Copy
them from the 1.7.0 tag if you still need them:

| Removed | Replacement |
|---|---|
| `common.sample_pairs`, `common.calib_gap` | none |
| `physical_grid.offset_correction` | `np.nanmedian(a - b)` |
| `paris_solve.working_shape` | `physical_grid.grid_shape(lo_xyz, hi_xyz, spacing_xyz)` |
| `paris_solve.load_pairs` | `paris_pair_check.load_pair_records` |

## Resuming a block checkpoint

Use the original pinned revision and runtime to preserve an in-flight run
across solver changes. The current solver checks the stored run identity before
advancing. Changes to the boundary/gauge policy, numerical solver options or
checkpoint revisions can make a run incompatible, including some runs that
used Jacobi.

Start a fresh run when upgrading a checkpoint made before the
exterior-constraint fix if constraints are present and a solve crop leaves
part of the domain outside it. The checkpoint identity also changed for runs
affected by the decoded-core energy guard. Compatible older checkpoints with
committed hard anchors are checked on reopen. A rounded stored anchor is
rejected. Keep the old checkpoint and its source revision if you need to
reproduce the previous run. See the
[compatibility history](../CHANGELOG.md#unreleased) and the
[block solver](../src/block_solver.py).
