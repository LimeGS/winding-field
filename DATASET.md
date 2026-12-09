# Configure your dataset

The software constructs fields from supplied observations and fibres. It does
not bundle an AFV, choose a scan, download model weights, infer a centerline or
derive a trustworthy calibration from a filename.

Start with the runnable synthetic example:

```bash
python examples/build_demo.py --output /tmp/winding-build-demo
```

Inspect its generated `dataset.json` and `field/`. For a real dataset, copy
[`examples/dataset.example.json`](examples/dataset.example.json) and replace
**all paths and physical/calibration values** with your dataset's declarations.
The example's numbers are schematic, not a recommended real-scroll calibration.

```bash
python tools/run_coherence.py global --config /path/to/my-scroll.json --output /path/to/new-field
```

Keep real data and run directories outside this checkout, and use a new output
directory for each attempt. In `global` mode, B2 is the default. Use
`--stages B1 B2 B3 B3-R B4` to select other signed stages and `--production`
to include reserved fibres. Stage selection and the production override apply
only to the global run. A failed signed solve stores `<stage>-FAILED.npy` for
diagnosis and returns a nonzero exit status. Arrival and pilot modes have
different publication and acceptance rules, described below.

## Coordinates and calibration

All arrays are **ZYX**; coordinate vectors and gradient components are **XYZ**.
The `grid` describes the world position of array node `[0,0,0]`, sample spacing
and array shape. Positions may have a nonzero or negative origin.

- `frame`: a nonempty identifier shared by all world-coordinate inputs.
- `voxel_um`: micrometres per **world coordinate unit**, not solver-grid pitch.
- `grid.origin_xyz`: world position of the first sample.
- `grid.spacing_xyz`: positive world-coordinate increments along XYZ.
- `grid.shape_zyx`: positive integer sample counts in ZYX order, at least two per axis.
- `sheet_step`: positive fixed raw-field increment corresponding to one nominal
  sheet. The reported winding coordinate is `W = phi / sheet_step`.
- `calibration`: how that scale was obtained. A description records provenance;
  it does not certify its physical correctness.

For example, `voxel_um=8` and `spacing_xyz=[4,4,4]` give a **32 µm** field grid.
Do not silently change calibration to improve an evaluation score.

## Fibre input

`afv.path` identifies a read-only SQLite AFV with `fibers` and ordered `blocks`
tables; ROI readers also use `block_bounds`. Stored point blocks contain
little-endian float64 XYZ coordinates. Neither the filename nor numeric fibre
IDs identify the coordinate system or establish lineage across files.

The explicit axis-aligned transform is:

```text
world_xyz = native_xyz * afv.scale_xyz + afv.offset_xyz
native_voxel_um = afv.scale_xyz * voxel_um
```

Declare `afv.native_frame`, positive `native_voxel_um` (scalar or XYZ vector),
positive `scale_xyz`, and finite `offset_xyz`. Rotations/reflections and arbitrary
file layouts require conversion to the supported XYZ representation first.
Available AFV metadata is checked against the declaration, including frame,
XYZ voxel coordinates, units and completion. Unrecorded coordinate facts remain
caller-declared; they are not guessed. Add `afv.sha256` to pin an exact file.

## Observations

Each `sources` entry names a local NPY or a Zarr **array** path/URI, its world
`frame`, `origin_xyz` and `spacing_xyz`. Choose the array/mip explicitly; there
is no URL template or implicit power-of-two conversion. Local paths resolve
relative to the configuration file. Arrays must be numeric ZYX volumes.
Use `sha256` to pin a local source file. For directory-backed or remote
Zarr arrays, omit the file digest. Observation receipts recorded by the
producer can bind the native crops it read.

CT reads from unsharded Zarr require a stored payload for each chunk sampled by
default. Other Zarr sources can request this check with `"missing_chunks": "error"`.
A stored shard can contain individual chunks with no payload. The loader rejects
sharded arrays in strict mode because it cannot verify the presence of each inner
chunk. Supply an unsharded source with verified coverage for this mode.

For a complete sparse acquisition whose fill value is known to be a physical
observation, set `"missing_chunks": "fill_value"` on that source. This policy
also supports sharded arrays and allows fill values to supply exterior anchors
or air. Its validity depends on the acquisition's coverage contract. NPY inputs
contain all array elements.

The raw-observation route uses:

- `ct`: CT for declared exterior anchors and optional visual QC.
- `surface`: foreground mask or surface scores. Weights use the declared
  `prediction.surface_threshold`, `material_weight` and `background_weight`.
- `nx`, `ny`, and (for signed vectors) `nz`: normal components.
- `density`: nonnegative raw density, multiplied by `prediction.density_scale`
  to obtain raw-field increments per world unit along the oriented normal.

`prediction.normal_encoding` supports:

- `signed_xyz`: the loader interpolates all three channels and normalizes
  the resulting nonzero vectors. Use `orientation.mode="provided"` for
  already oriented inputs, or `"radial"` to apply the supplied centerline
  prior to the sampled vectors.
- `hemisphere_xy` with `orientation.mode="radial"`: the existing byte encoding
  `x=(nx-128)/127`, `y=(ny-128)/127`, positive reconstructed Z, followed by a
  supplied radial orientation prior. The decoder orients native directors before
  interpolation. Co-registered component grids support arbitrary spatial
  variation. Staggered grids require shared sample corners or a component that
  is constant on the full native stencil of its partner at each requested point.
  Other staggered inputs need co-registered components from the source producer.
  Where oriented directors cancel exactly, a positive target density requires a
  resolved direction. A zero density can still describe a zero gradient.

Radial orientation needs `orientation.centerline` with `path`, matching `frame`
and optional `sha256`. Its JSON contains `control_points` with `x`, `y`, `z`;
the existing model interpolates a centerline along Z. This is an orientation
prior, not physical sheet truth. Use supplied signed channels when that model
does not fit the volume.

`prediction.surface_scale` converts surface values to probabilities for local topology.
The prior-seed visual probe selects positive prior pixels; provide a suitable
foreground prior rather than assuming every nonzero soft score is paper.

### Multi-head winding-surface observations (`winding_phase`)

When `prediction.normal_encoding` is `"winding_phase"`, the solver consumes
dense volumetric surface probability, unit surface normal (defined up to global
crop sign), continuous scalar `phase` ($\Delta\phi \approx \pm 1$ turn per wrap),
and optional L2-normalized per-voxel `embedding` vectors from either:

- `sources.winding_tiles`: a SHA-pinned JSON manifest (`schema: "winding-tiles-v1"`)
  listing overlapping compressed `.npz` crops (for example `192³` tiles exported
  with `tools/export_winding_surface_tiles.py`), each verified by its own
  lower-case `sha256`, `origin_xyz`, and `shape_zyx`. Notice `sources.winding_tiles`
  only requires `path`, `frame`, and `sha256` (`origin_xyz` / `spacing_xyz` are
  optional because per-tile geometry lives inside the manifest); OR
- Stitched 3D/4D volume sources: `sources.ct`, `sources.surface`, `sources.nx`,
  `sources.ny`, `sources.nz`, `sources.phase`, and optional 4D `sources.embedding`.

With `orientation.mode = "tile_sync"` (or `"radial"` / `"provided"`), the loader
first aligns per-voxel normals inside every crop to $+\nabla\phi_c$ so each
crop retains a single binary sign $\sigma_c \in \{-1, +1\}$, solves global
$\mathbb{Z}_2$ overlap synchronization across intersecting crops (using weighted
normal cosine and phase correlation, anchoring component polarity against
`orientation.centerline` when provided), and applies confidence-weighted
anti-aliased filtering before resampling onto the solver grid.

Under `prediction.normal_encoding = "winding_phase"`, non-nodal runners
(`tools/run_coherence.py` `global` / `local` / `continuous-pilot` and
non-nodal `src/whole_reference.py`) additionally accept:

- `constraints.phase_pair_weight` (nonnegative float, default `0`): weight on
  short-range multi-wrap `Δphase` `StencilConstraints` rows sampled along
  normals and across gaps within a single tile.
- `constraints.max_phase_span_turns` (`(0, 6.0]`, default `5.5`): upper phase-span
  cap matching the short-range reliability horizon of predicted `phase`.
- `constraints.embedding_pair_weight` (nonnegative float, default `0`): weight on
  same-sheet `target = 0` tangential pairs with high `embedding` cosine and low
  `|Δphase|`.
- `constraints.embedding_min_cosine` (`(-1, 1]`, default `0.85`): cosine floor for
  intra-sheet `embedding` pairs.
- `constraints.afv_cut_phase_turns` (`> 0`, default `0.45`) and
  `constraints.afv_cut_min_cosine` (`[-1, 1]`, default `0.25`): thresholds used
  by `annotate_fibre_breaks` to insert `break_before` cuts where an AFV polyline
  jumps across wraps in predicted `phase` / `embedding`.

## Anchors and reusable caches

A prescribed value, positive reference penalty or absolute observation can
set the field level. When the built-in row solver needs a gauge, it checks
whether shifting every node by the same amount affects any positive-weight
row or changes the relative responses within a consensus group. It pins node
zero only for shift-invariant rows. If it detects an absolute level that
the chosen precision cannot resolve reliably, it rejects the solve.
The `gauge` receipt identifies which problem the reported field bound covers.

If justified, `context.exterior_faces` lists selected grid faces (`x_min`,
`x_max`, `y_min`, `y_max`, `z_min`, `z_max`) and `context.exterior_authority`
records the evidence. The raw global route pins a face node to zero when its
nearest CT sample equals `context.black_value` (default zero). The sampler
compares the native CT intensity with the exact numeric value parsed from
JSON. Nearest-neighbour selection evaluates both affine grids exactly from the
declared binary64 origins, spacings and integer node indices. A face uses
the same global indices as the volume. Exact midpoint ties select the
higher source index, and samples outside source support are rejected.
The sampler preserves distinct 64-bit integer and floating-point values.
CT classification requires IEEE gradual underflow and rejects a host mode
that flushes subnormal values to zero. A background value outside the CT dtype's range or between two representable
intensities matches no samples. Use a JSON integer for a 64-bit integer code.

The standalone `whole_reference` route requires at least ten such distinct
face nodes. The arrival routes additionally require observed air and finite
fixed support on a declared face. A black CT sample classified as material
by the surface threshold is excluded from arrival support and seeds.

Alternatively, a `cache` object supplies four `{ "path": ..., "sha256": ... }`
entries: `target`, `weights`, `fixed`, `metadata`. Target is `ZYX×3`; weights and
fixed are matching ZYX arrays. Finite fixed values are anchors; NaNs are unpinned.
Cache metadata must match the configured `frame`, `voxel_um`, `step`, origin,
spacing and shape. Hashes are mandatory. Global cache-only construction does not
need to reopen prediction sources; CT-dependent tools still need CT declarations.

If a cache configuration also declares prediction/orientation settings or
non-CT observation sources, those declarations must match the cache metadata's
`observation_config`. Current observation producers write that binding. A legacy
cache without it can be used with a cache-only configuration, but cannot silently
override contradictory declarations about those predictions.

When `context.exterior_faces` is supplied with a cache, the global runner
checks the cached fixed values against the requested boundary conditions.
Every black CT node on a declared face must be fixed at zero, and every
other node must be unpinned. Nonempty face lists require a readable CT.
An explicitly empty list requires all cached nodes to be unpinned. Omitting
`exterior_faces` selects the cached fixed values as the boundary authority.
For an independently prepared mask, preserve its acquisition and boundary
provenance with the cache.

## Construction settings and artifacts

Supported solver settings are `device`, positive `rtol`, positive `field_atol_turns` and positive integer `maxiter`. The `--device` option on the coherence runner overrides the dataset device for real-data modes.
Set `solver.field_atol_turns` to require a conservative upper bound on the maximum algebraic error in the winding coordinate. The signed global, local and whole-reference routes multiply this value by the declared `sheet_step` to obtain the solver's raw-field tolerance. Receipts report the requested and achieved bound in turns. The bound concerns the discretized objective and its declared gauge or anchors. Physical sheet identification requires separate evidence.

In coarse and continuous tile pilots the bound applies to the decoded assembled field on the global equations with fixed outer faces. Coarse, monolithic comparison and individual tile solves use their own residual criterion. The standalone coarse pilot accepts `--field-atol-turns` to override the dataset value.

Both `tools/run_coherence.py continuous-pilot` and the standalone
`src/coarse_reference.py` return success only when all comparison gates
pass and the assembled field satisfies the global residual tolerance and
any requested field-error budget. Inspect `comparison_passed`,
`global_residual_converged` and `global_converged` in the pilot receipt
to identify a failing gate. A failed run can still write
`pilot/assembled.npy` for diagnosis. Use the receipt to decide whether to
accept the run.

For a receipt from this or an earlier version, point `RUN` at the output
directory and run

```sh
jq -e '.status == "PASS" and .global_converged == true' "$RUN/pilot/receipt.json"
```

With a field budget, the pilot evaluates the declared target, nodal weights, spacing and pair weight before any float32 solve conversion. External reference samples used as hard faces retain binary64 precision. If a stored face differs from its prescribed value, the receipt reports `max_anchor_error` in raw field units and leaves the field error bound unset.

Sealed prediction applies the bound to the candidate. The legacy initializer and baseline comparison use the legacy residual test. Standalone legacy construction and the pure unsigned `arrival-boundary` route reject `field_atol_turns`. In a mixed local run the signed stages use the field budget and B5 uses its separate arrival tolerance.
Constraint settings are `pair_weight`, `pitch_mm`, optional positive `trace_target`,
and local/legacy `fiber_limit` / `pair_limit`. A `trace_target` normalizes operator
strength from geometry before solving; it is not a fitted field scale. Unknown
solver/constraint settings fail instead of silently using defaults.

Settings also have to be supported by the selected method. Global/local
coherence and continuous pilots accept `pair_weight`, `pitch_mm`, and
`trace_target`; uncapped modes reject local/legacy caps. Nodal whole-reference
and local nodal producers reject uniform-sampling or trace-matching knobs they
cannot apply. A pilot consuming frozen continuous constraints takes its operator
parameters from that artifact, rather than silently replacing them. Explicit
raw nodal inputs retain their own applicable weight/cap settings.

`rtol` is a CG relative tolerance. The CPU-only `arrival-boundary` mode rejects
CG `rtol` and fibre-constraint settings; use `context.arrival_tolerance` for its
absolute residual tolerance and `solver.maxiter` for the iteration budget.
Local mode applies CG settings to its signed stages and the arrival tolerance
to its unsigned stage. B5 stops when the reachable set stabilizes and the
maximum absolute Bellman update is within tolerance. The check uses the
internal iterate before the FP32 output cast. Read the solver's `converged`
flag even when `arrival.npy` or `B5.npy` is present. The local B5 subcrop
uses only the parent exterior faces that it retains.

Optional `artifacts` entries use `path`, optional `sha256`, and optionally a
matching world `frame`. The coherence runner consumes `split`, `reference_field`,
`reference_metadata` and `evaluation_case` as needed by its selected mode.
Legacy annotation-driven runs use `annotations`. A supplied split must bind the
selected AFV. Without a split, global construction is an all-input development
run with no held-out claim; `--production` explicitly uses all fibres.
The shared local/legacy observation loader also respects a configured split.

External references with support masks must bind them by file/array hash.
Both fine and coarse resampling check the actual positive-weight stencils;
finite values outside declared support cannot become anchors. Continuous-
constraint sidecars must agree on physical units and any declared calibration;
nonzero targets require an explicit calibrated step. Automatically evaluated
pilot outputs pass their producer-bound support to the full evaluator, including
preflight and output manifests.

`context.calibration_ids` can request lineage/length splitting with explicit
calibration antecedents; `split_seed` controls its deterministic assignment.
No old collection's reserved IDs or inspected regions are inherited.

Other entry points retain their specialized operation arguments:

- `src/whole_reference.py --config ... --output ...`: coarse reference, with
  explicit exterior faces; optional development receipts must agree with the
  configured scale.
- `src/coarse_reference.py --config ... --output ...`: bounded refinement;
  origin/size/step and reference/continuous-constraint flags are explicit overrides.
- `src/paris_solve.py --config ... --output ... --prediction-only`: legacy
  index-grid method with declared calibration; ridge estimates are diagnostics.
- `src/sealed_predict.py predict --config ...`: sealing workflow, also requiring
  the chosen geometry manifest and development receipts.

Historical `paris_*` module filenames remain for import familiarity. Select
the scan and coordinate system through the dataset.

## Certifying saved results

Set `artifacts.certificate_plan` to an object with the plan's `path` and
`sha256` to require certification of all selected `tools/run_coherence.py`
field outputs. The plan maps paths relative to the run directory (such as
`B2.npy`) to independent specifications and hash-pinned requests. Successful
certificates and the `CERTIFICATION.json` summary are written to a sibling
directory with the suffix `.certificates`. Rejected fields can remain on disk
for diagnosis and the runner returns failure. On the coherence runner,
explicit `--certificate-plan` and `--certificate-output` arguments override
the configured plan and can select a subset. If every requested field must
be checked, use the pinned dataset plan without that override.

The standalone keys are `whole_certificate_plan` for the whole reference,
`pilot_certificate_plan` for the continuous tile pilot, `legacy_certificate_plan`
for the legacy publisher and `sealed_certificate_plan` for sealed prediction.
Without a configured or explicitly supplied plan, outputs carry their numerical
solver status. Use [the verification guide](lean-verification/README.md#owner-proofs-and-configured-publication)
for plan entries, supported certificates and the required Lean toolchain.

## Evaluation and surfaces

See the [benchmark guide](benchmarks/winding/README.md) for portable frozen cases,
optional human controls and explicit native-to-world geometry. Construction and
scoring remain separate. A missing split or annotation is not an independent
holdout and is not replaced with fabricated references.

Surface probe/export/atlas tools now live exclusively in winding-field-cli.
They consume this same dataset configuration; `context.surface` remains opaque
to the core's numerical routines. Its configuration schema checks the allowed
setting names. See the [CLI surface tool guide](https://github.com/LimeGS/winding-field-cli/blob/main/docs/SURFACE_TOOLS.md)
for configured CT/prior sampling, frozen seeds, TIFXYZ geometry and optional patch evaluation.

## Migrating older commands

- Replace `--root`, implicit data-directory searches and inferred AFV names with
  `--config`. Use a fresh output directory.
- Pass an explicit AFV path to `common.load_fibers`; the scroll lookup registry
  has been removed. `compile_fibres` requires explicit physical voxel units.
- Observation loaders require the validated dataset object. Bounds, source
  sampling, orientation and scale come from that object.
- Pair/split tools no longer inherit historical Z windows or reviewed regions.
  Supply those policies explicitly to reproduce a historical protocol.
- The audit freezer takes `--config` with `context.holdout` containing
  `buffer_world`, `margin_world`, and `alignment_xyz`; its domain and working
  grid come from the configuration. Labels are still copied opaquely with
  restrictive permissions.
- Keep original datasets, cases, seals and outputs immutable. A new configuration
  or coordinate context is new evidence; do not rewrite old hashes to hide it.

Portability is tested with synthetic frames and physical transforms. It does
not establish physical correctness for every real roll, prediction model or
fibre collection. The README's measured samples retain their original source
and artifact identities. Data permissions remain governed by [DATA.md](DATA.md).
