# Changelog

Notable changes to `winding-field`. Format: [Keep a Changelog](https://keepachangelog.com/en/1.1.0/);
versions follow the GitHub releases.

## [2.1.1] - 2026-12-12

### Added
- Ship `winding_surface_observations` in the core wheel for use by winding-field-cli (#48).
  It synchronizes tile signs, builds short-range phase and intra-sheet embedding constraints,
  and filters AFV edges at suspected sheet jumps.
- Support `winding_phase` datasets and export winding-surface tiles with
  `tools/export_winding_surface_tiles.py`.

## [2.1.0] - 2026-12-09

### Added
- Proved consensus-group rank-1 coarse Galerkin assembly, symmetry, and crop-versus-global equivalence in `lean-verification/WindingPilot/Consensus.lean`, exposed `"consensus-galerkin"` in `galerkin_bridge`, and verified numerical parity against `CoarseSpace.add_block` in `test_galerkin_bridge.py`.
- Added per-owner partitioned squared free-residual proofs (`WindingPilot.Owned`) and the `sqrt`-free spanning-forest resistance `L∞` error-bound verifier (`WindingPilot.Resistance`, `resistance_max_error_turns` in `certificate_chunks.py` and `certify_field.py`), supporting large FP32/FP64 volumes, `BlockStore` checkpoints, and soft 1-node ground pins without an external exact minimizer witness (`280` audited declarations total).

### Changed
- Parallelized guarded coupled-colour block solves across the local worker pool in `src/block_solver.py`: blocks whose crop or exterior reads do not touch an in-flight core of the same colour run concurrently while preserving identical commits, guard records, and checkpoints (#44).
- Converted the 13 concrete test vectors in `lean-verification/WindingPilot/Examples.lean` from `theorem` to `example` and deduplicated shared `total_*` summation helpers into `WindingPilot.Galerkin`.
- Tightened `lean-verification/WindingPilot/Galerkin.lean` and `galerkin_bridge` so nearest-neighbour `gridStencils` use `cropAssembledEntry` without exterior reads under the `halo ≥ 1` invariant (`CropCoversOwnedStencils`), with an explicit `halo_zero_drops_coupling` counterexample, while arbitrary-range pair rows use explicit exterior free/fixed reads.
- Documented the declaration breakdown (`280` audited theorems/lemmas vs. `13` `example` vectors) and the runtime `src/field_accuracy.py` vs. offline `certify_field.py` trust boundary in `lean-verification/README.md`.

## [2.0.1] - 2026-11-30

Fixes found by running winding-field-cli's suite against 2.0.0.

### Fixed
- A constraint endpoint one ulp from a node plane (a physical boundary, a nextafter
  endpoint, a coordinate converted with roundoff) was refused with "positive constraint
  interpolation weight is too small for an exact partition of unity". The positive corner
  now keeps one 2**-53 lattice unit, taken from the largest corner, so it stays on its side
  and the partition of unity stays exact.
- A chunk holding an exact anchor was encoded about the anchor itself, which raised its
  float32 quantization and could fail a global residual check at the solver's `rtol`
  (1.4e-6 against 1e-6 in a CLI pipeline). The offset now starts at the anchor and moves
  toward the chunk mean by a float32 step; anchors stay exact. Block identities record
  `checkpoint_codec_revision: 2`, so 2.0.0 checkpoints start a fresh run instead of mixing
  encodings.
- The two-level Schwarz divergence stop no longer fires on the roundoff floor. Local solves
  stop at `rtol`, so the relative residual levels off a few times above it and can rise
  slightly there; only rises to above 100 x `rtol` count as divergence.

## [2.0.0] - 2026-11-30

First stable 2.0 release: everything in 2.0.0b1 plus the changes below.

### Fixed
- Continuous and standalone tile pilots require every comparison and the assembled
  field's global convergence criteria to pass before returning success.
- Exterior CT anchors use native nearest-neighbour intensities, including 64-bit codes.
  A cache with declared exterior faces must match those boundary conditions.
- An unresolved absolute observation raises an error when the solver needs a gauge.
  Built-in difference and consensus constraints preserve the uniform shift.
- The frozen evaluator scores FP16 fields. The Schwarz/tiles benchmark accepts
  `--require absolute` to gate the raw field, pin and unshifted residual.
- Per-owner exact quadratic certificates now include a kernel-checked global
  minimum theorem tied to the saved values, declared rows, anchors and partition.
  The verifier reads saved IEEE field values from their bit patterns, including
  subnormals.
- Exact grid samples use only contributing corners. AFV fibres validate block continuity.
  Hemisphere directors preserve off-seam components across crops. Both arrival routes
  honor CT/material conflicts and CT sources declare how missing chunks are interpreted.
- Absolute observations can determine the field offset when their response to
  a constant shift is distinguishable from roundoff. Solvers report residuals across
  representable scales, robust fits use the Huber objective, and tile comparison receipts
  distinguish agreement from convergence of the assembled field.
- Reserved geometry metrics check source identity, frame, observation support, fitted
  scale and signed sheet order. Physical validation reports the number of eligible traces.
- Checkpoints publish immutable coarse corrections alongside the manifest and preserve
  prescribed anchors in the decoded field. Resume checks already committed anchors in
  older checkpoints before advancing.
- The active local energy guard checks the core as decoded by the checkpoint codec.
  A colour batch containing coupled cores runs sequentially against the latest
  accepted updates. Opaque constraint providers are conservatively treated as
  coupled. Batches known to be independent can still run in parallel.
- Block solves read prescribed exterior fibre endpoints at their exact values, including
  before the owning block is first written. A pending coarse correction applies only to
  free nodes. Two-level Schwarz measures each residual against the same global reference
  norm and keeps that norm in the checkpoint. Runs with constraints and crops that leave
  part of the volume outside must start a fresh run directory when upgrading from a
  revision that predates this fix. A previous checkpoint can still be used with
  its original version.

### Added
- Optional field-error tolerances for supported quadratic and robust solves, in field units
  at the low-level solver and in turns in dataset configurations. Reopened complete block
  fields can request a final global residual check.
- [Lean proofs and bridge tests](lean-verification/README.md) cover fibre selection,
  Galerkin assembly, owned residuals, consensus groups and guarded energy steps.
- An independent verifier checks saved FP32/FP64 fields and complete checkpoints against
  a declared model. Supported requests include quadratic optimality and error budgets,
  robust objective gaps, arrival errors and the legacy gauge. Exact independent rows can
  use proofs per owner. Core publishers can require hash-pinned certificate plans.
- The wheel and sdist ship the Lean project. With Elan on PATH,
  `python -m field_certification` can certify a field outside the checkout. The required
  Lean CI job checks both distribution formats.

## [2.0.0b1] - 2026-11-27

Published prerelease for the 2.0 series. For checkpoint compatibility and
removed helpers, see [migration](docs/MIGRATION.md).

### Added
- `solve_blocks(colours=8)` enables colour-batched sweeps with optional `local_workers`
  and `local_devices`. Batch membership uses the parity of the chunk key. Requires
  `checkpoint='sweep'` and `halo <= chunk`. The colouring is part of the run identity.
- `solve_field`/`solve_blocks(preconditioner="amg")` (`field_amg.py`): smoothed-aggregation
  AMG built on free nodes only; recorded in the block identity only when not `jacobi`.
- Two-level Schwarz with a flexible-CG outer iteration (`field_schwarz.py`); each tile's
  operator and AMG hierarchy are reused across sweeps.
- `GpuLease(query_interval)` may reuse a recent NVIDIA inventory between rechecks
  (default 0, unchanged).
- `solve_blocks(coarse_factor=k)` (`field_block_coarse.py`): out-of-core two-level
  multiplicative Schwarz over the block sweeps; the factor is part of the run identity.
- The block solver accumulates its coarse residual over owned cores in a stable
  order and solves the restricted coarse system in memory. By default it uses a
  sparse direct factorization up to 20,000 active coarse unknowns and
  AMG-preconditioned CG above that limit. Coarse Schwarz uses a symmetrized
  operator, a diagonal support floor and an energy-scaled step. Residual growth
  can trigger shortening of local core updates and stop a diverging run.
- `solve_blocks(checkpoint="sweep")`: committed cores stay in memory and are published
  once per sweep; the default `"block"` is unchanged.
- `field_memory.plan_memory`: picks a host-memory tier (`disk`, `field`, `all`) from the
  memory available at start and maps it to the block solver's checkpoint mode.
- `solve_field`/`solve_blocks(kernel="fused")` (`field_kernels.py`, opt-in): the PCG
  iterations run as three Triton GPU kernels (stencil + p.Ap, update + dots, direction)
  instead of ~40 PyTorch ops, for Jacobi and the outer AMG iteration. Same system and
  stopping rules, deterministic reductions, final residual still measured with the eager
  operator. The receipt records `kernel` (`fused-v1`, or `eager` + `kernel_fallback` off
  CUDA, with discrete pairs or `spectral`); `solve_blocks` adds `kernel` to the identity
  only when fused and reports `solver_kernels`. Eager receipts, identities and checkpoints
  are unchanged. New optional extra `fused` (Triton; bundled with Linux CUDA PyTorch).

### Changed
- AMG CPU setup uses multithreaded free-node assembly and coalescing. Set
  `threads=` on `assemble_free_operator` or `AMGPreconditioner` to control
  assembly parallelism. The row-blocked Galerkin product releases completed
  coarse rows as it builds. [Implementation and CPU measurements](https://github.com/LimeGS/winding-field/pull/26)
- AMG setup builds the strong graph, matching, aggregation, prolongation and
  coarse operators in row blocks. It compacts each level and releases failed
  device allocations before falling back to the host. On a GTX 1660, the
  measured increase in peak allocated GPU memory during setup for a synthetic
  128³ tile fell from 2.968 to 1.225 GiB (86.2 to 35.6 bytes per fine
  nonzero). The 192³ tile reached 30.4 bytes per fine nonzero with the new
  build. The comparison revision fell back to the host at that size. The
  release measurements leave 416³–448³ peak VRAM and setup time on a
  production GPU open. Matching ties resolve to the last entry.
  [Benchmark conditions and results](https://github.com/LimeGS/winding-field/pull/28)
- AMG Chebyshev smoother: the upper eigenvalue bound is min(scaled row-sum norm,
  1.3 x a 40-step power estimate). The old estimate could fall up to 23 % short and
  intermittently break CG; AMG results keep their accuracy.
- `field_store.py` commits chunks uncompressed; decoded values are unchanged.
- `NpyObservations` and `NpyFixedValues` share one pinned-NPY open and recheck; their
  errors now read `<label> hash differs`, `<label> is not a memory-mappable NPY array`
  and `<label> file or header changed`.

### Removed
- `common.sample_pairs`, `common.calib_gap`, `physical_grid.offset_correction`,
  `paris_solve.working_shape` and `paris_solve.load_pairs`: nothing called them.
  Replacements are in the [migration guide](docs/MIGRATION.md#moving-from-1x-to-the-20-series).

## [1.7.0] - 2026-11-21

### Added
- `solve_blocks(partial_order=True)`: `order` may list only the owned chunks; the
  others are never solved or stored, and a required `fixed` provider supplies their
  values inside owned halos. Full-order identities and checkpoints are unchanged.

### Documentation
- README reorganized: what it is, where it fits, quick start, then details.
  Method, results and migration moved to `docs/`; developer notes to `docs/dev/`.
- Added this changelog and a code of conduct.

## [1.6.0] - 2026-11-20

### Added
- Verification loop: `tools/verify.py` (public API, golden solver outputs, README
  examples, cross-version checkpoint resume against the base branch), `REVIEW.md`
  diff-triggered checklist; CI runs the base commit's verifier.
- Opt-in block-solver nonconvergence policy: `nonconvergence_policy="continue"`
  commits maxiter-exhausted local solves and reports `local_solves_converged`;
  breakdowns always fail; default `fail` unchanged. The interim source version
  was 1.5.4. This change shipped in the [1.6.0 release](https://github.com/LimeGS/winding-field/releases/tag/v1.6.0).

## [1.5.3] - 2026-11-18
- Optional advisory observers.

## [1.5.2] - 2026-11-16
- Exact physical stencil boundaries.

## [1.5.1] - 2026-11-09
- Solver performance and CLI-ready numerical core.

[Unreleased]: https://github.com/LimeGS/winding-field/compare/v2.0.1...main
[2.0.1]: https://github.com/LimeGS/winding-field/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/LimeGS/winding-field/compare/v2.0.0b1...v2.0.0
[2.0.0b1]: https://github.com/LimeGS/winding-field/releases/tag/v2.0.0b1
[1.7.0]: https://github.com/LimeGS/winding-field/compare/v1.6.0...v1.7.0
[1.6.0]: https://github.com/LimeGS/winding-field/compare/v1.5.3...v1.6.0
[1.5.3]: https://github.com/LimeGS/winding-field/releases/tag/v1.5.3
[1.5.2]: https://github.com/LimeGS/winding-field/releases/tag/v1.5.2
[1.5.1]: https://github.com/LimeGS/winding-field/releases/tag/v1.5.1
