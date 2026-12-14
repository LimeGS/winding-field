# Evaluate a saved candidate

`evaluate.py` evaluates an existing field against a frozen, hash-bound case.
It does not import PyTorch, construct constraints, train a model or invoke a
winding solver. Its result is `PASS_EVALUATED` (evaluation completed), **not** a
physical-acceptance claim.

## Run from the repository root

The evaluator needs Python 3.11 through 3.14, NumPy, SciPy and tifffile. For an evaluation-
only environment, `python -m pip install numpy scipy tifffile` is sufficient;
installing the winding library and its Torch dependency is unnecessary.

For a complete numerical first run:

```bash
python -m pip install numpy scipy tifffile
python examples/benchmark_demo.py --output /tmp/winding-benchmark-demo
```

This creates all case inputs, a synthetic candidate and analytic separation
checks. Its v2 case declares a synthetic frame and physical transform; it contains
no real scan data or human annotations. The evaluator's `human` result key holds those synthetic
separation checks in this demo. The generated `inputs/case.json` is a complete
example of the case contract, and `evaluation/` contains scores and input/output hashes.

Set `CASE`, `FIELD`, `METADATA` and `NEW_RUN` to your local case descriptor,
candidate NPY, candidate sidecar and a **new** output directory:

```bash
python benchmarks/winding/evaluate.py \
  --case "$CASE" --field "$FIELD" --metadata "$METADATA" \
  --output "$NEW_RUN-preflight" --check-only

python benchmarks/winding/evaluate.py \
  --case "$CASE" --field "$FIELD" --metadata "$METADATA" \
  --output "$NEW_RUN"
```

For a masked candidate, add `--support "$SUPPORT"` with a boolean NPY of
the same shape as the field. Its expected file SHA-256
must be in metadata (`support_sha256`) or supplied with
`--support-sha256 "$SUPPORT_SHA256"`, taken from a trusted producer receipt.
Metadata may alternatively bind C-order array bytes with `support_array_sha256`.
All supplied expectations must agree. A declared mask cannot be omitted.

Use a different output directory for each attempt. Exit 0 means preflight or
evaluation completed; exit 2 means an input/verification error. An existing
output is never overwritten. `ERROR.json` records failures in a newly created run.

## Case contract, version 2

A case is a JSON document with:

| Field | Meaning |
|---|---|
| `schema` | `winding-benchmark-case-v2` |
| `scope` | Frozen selection key, e.g. `whole_coarse` or `fine_assembled` |
| `frame` | Nonempty world-frame identifier matching the candidate and references |
| `voxel_um` | Positive micrometres per world-coordinate unit |
| `native_to_world` | Positive XYZ `scale_xyz` and finite `offset_xyz` for stored AFV coordinates |
| `population` | `all` or `all_and_reserved`; the latter requires a valid supplied split |
| `step` | Fixed calibration declared by the case publisher |
| `expected_selected` | Expected population size, including unavailable predictions |
| `expected_human` | Number of supplied reference pairs; zero when no reference is supplied |
| `human_method` | Selected method key in the supplied reference file, when present |
| `requires_support` | Whether a candidate support mask is mandatory |
| `synthetic` | Optional boolean, default false; marks demonstration tables and receipts |
| `artifacts` | Required `selection`, `plan`, `seal`, `audit`, `afv`; optional `split`, `human`. Each entry has `path` and `sha256` |

Artifact paths are absolute or relative to the case JSON. The seal binds selected
pairs to their plan; the plan/audit binds the original AFV. The balanced split is
validated against that AFV when supplied. Without a split, an `all` case checks
selected IDs against the AFV database and reports reserved diagnostics as not
evaluated. Missing human references are not replaced by predictions or fake labels.
A reserved table also requires evidence about the candidate fit. Its sidecar can
supply `fibre_fit` with an `audit` path relative to the sidecar, the file's
`sha256`, and `ids_key` selecting `pair_fibre_ids`, `fibre_ids`, or the nodal whole-reference
key `used_fibre_ids` in that audit.
The audit records the contributing IDs, `production: false`, the AFV SHA-256
and `split_assignment_sha256` (the validated split's semantic `manifest_sha256`).
The evaluator checks that every contributing ID belongs to the case's training
partition. For a production fit, a different split or a historical field lacking
this provenance, the full-population tables remain available. The reserved
summary records `reserved: null` and the receipts explain why. When the
evaluator uses a fit audit, a mismatch with its declared digest fails preflight.

The case is supplied by the benchmark curator,
independently of candidate scores. Changing its hashes/population creates a
different case, not another result on the same benchmark.

Coordinates are converted by `world = native * scale_xyz + offset_xyz`.
The plan's `native_voxel_mm` (scalar or XYZ vector) must agree with
`scale_xyz * voxel_um / 1000`. There is no implicit `/4`, scan registry or fixed
physical voxel size. Fibre-pair sampling uses trilinear interpolation with a
one-node outer margin. With an explicit support mask it requires all eight
stencil corners at each endpoint, even at an exact grid node. The human
separation control uses a zero-node outer margin and checks support in its
in-domain stencil. Different resolutions
and support may change physical coverage and must be reported alongside errors.

Older `winding-benchmark-case-v1` descriptors remain usable when explicit
coordinate information is available. If it is absent, pass `--config dataset.json`
to supply the matching frame, AFV and native/world geometry without modifying
the original case, plan, selection or seal. That configuration becomes another
hashed input. Alternatively, create a new v2 descriptor referencing the original
immutable artifacts. A changed coordinate context is not the same benchmark.

Real AFVs, coordinate selections and human source rows are not distributed here.
Case descriptors and their full input hashes belong with the external data/run
bundle. Acquire the authorized data bundle and adjust paths while
preserving those identities; do not recreate a selection after seeing errors.

## Candidate contract

Supply a real ZYX scalar NPY with at least three nodes per axis. The evaluator
scores FP32 and FP64 directly. It promotes stored FP16 values exactly to FP32
before interpolation and converts integer fields to FP64. Preflight records
both the stored and interpolation dtypes. The JSON sidecar supplies
`field_sha256`, `frame`, `origin_xyz`, positive `spacing_xyz`, `shape_zyx`,
`voxel_um`, and `step`. Frame/units/calibration must match the case; no score-based rescaling or
offset fitting occurs. Version 2 requires the candidate to declare its unit. Nonfinite values are allowed only outside explicit support.

An optional `solver` receipt is respected: if present, `converged` must be true.
If `pilot_gate_status` is present, it must be `PASS`. An absent solver receipt
does not claim convergence; it permits evaluating predictions from other kinds
of producers. Numerical success never certifies physical sheet identity.

## Evidence emitted

- `PREFLIGHT.json`: input and evaluator-source hashes, coordinate transform,
  physical units, population, counts, environment and declared candidate receipt.
- `predictions.npz`: sampled endpoint values and per-pair errors in frozen
  selection order; unavailable values remain NaN.
- `SUMMARY.json` / `TABLES.md`: all-fibre and reserved tables, human separation,
  constant and 0.1-compressed controls, and independent interpolation checks.
  Relative winding labels also produce a signed count and an ordering score.
  Ordering uses the label direction as supplied and excludes tied labels;
  magnitude accuracy remains comparable to historical tables.
- `MANIFEST.json`: hashes of the other output files. A preflight-only run
  produces `PREFLIGHT.json` and the manifest. A full scoring run rehashes
  registered inputs before publishing its summary. Keep inputs immutable
  throughout either run.

## Optional CT/winding pictures

CT rendering lives in [winding-field-cli](https://github.com/LimeGS/winding-field-cli/blob/main/docs/SURFACE_TOOLS.md).
The core evaluator ignores the optional `visualization` block, including during
`--check-only`; unavailable CT archives do not prevent numerical scoring.

With the CLI and its `plot` extra installed, render the same saved candidate to
a separate new output directory:

```bash
winding-field ct-visuals --case "$CASE" --field "$FIELD" \
  --metadata "$METADATA" --output "$NEW_VIEWS"
```

The CLI guide documents the unchanged frozen CT archive contract, support masks,
visual preflight and image manifests. Numerical scores remain in the benchmark
output; images and their receipts belong to the CLI output.

## Numerical comparison

The independent NumPy sampler checks coverage and raw values against SciPy. The
comparison permits `2e-5` absolute error plus half an output-dtype ULP for SciPy's
rounding; the observed raw discrepancy and maximum allowance are reported.
Controls retain candidate coverage. Constant/compressed fields may look excellent
on intrafibre consistency while failing separation; there is no combined score
that hides this trade-off.

## Code and producer boundary

- `metrics.py`: deterministic pair sampling, support-aware evaluation and summaries.
- `interpolation.py`: independent NumPy interpolation verification.
- `test_*.py`: synthetic regressions for the public evaluator.

The evaluator reuses solver-free helpers in `src/` (`common`, `patch_check`,
`paris_pair_check`, `evaluation_split`, `dataset_config`). It accepts saved
predictions from any producer that satisfies the case's frame/units contract.
The project's current producer runner is `tools/run_coherence.py`; generating
fields and evaluating them remain separate operations.

## Schwarz numerical and physical measurements

Run these from the core repository. Precision and throughput exercise the disk-backed solver directly. They print JSON and optionally write it to a new file with `--output`.

| Driver | Measurement |
|---|---|
| [schwarz_precision.py](schwarz_precision.py) | Two anchored blocks with fractional crossing pairs against a separately assembled dense FP64 least-squares solution. Reports the largest error before encoding, after decoding, and from the codec alone. |
| [schwarz_throughput.py](schwarz_throughput.py) | Configurable grid, actual coarse and local solves, checkpoint I/O and analytic field error. CUDA timings synchronize the device. Reports peak allocated and reserved PyTorch memory. |
| [compare_schwarz_tiles.py](compare_schwarz_tiles.py) | Two production CLI solve paths on the same frozen prepared volume and shared prior. Measures raw and phase-aligned error against a global SciPy reference, coverage and free-node residual. Optional independently annotated sheets supply physical distances. |
| [schwarz_trace_holdout.py](schwarz_trace_holdout.py) | Removes complete streamline IDs before fitting the prior and both routes. Reports field variation along the held-out automatic traces, with coverage on source-supported vertices. |

For precision, select the actual device and kernel. Use the throughput driver for accelerator timings at a representative volume and pair count. Check each device with the same tolerances, sweeps and kernel settings. The throughput driver's module documentation includes an eight-block 256³ example and its memory budgets.

```sh
python benchmarks/winding/schwarz_precision.py --device cpu --output precision-cpu.json
python benchmarks/winding/schwarz_precision.py --device cuda:0 --kernel eager --output precision-gpu.json
```

For the CPU route comparison, point `PYTHONPATH` to this checkout's `src` and the CLI checkout's `src` and install their numerical dependencies. The small-ROI experiment uses a manually staged pair of overlapping tiles and the CLI's field solve and overlap merge. The SciPy reference independently assembles the linear system from the CLI's sampled grid inputs and selected pair endpoints. `--cli-source-archive` optionally binds the two CLI source files to the ZIP containing their revision. Both drivers require an ordinary isotropic prepared grid with room for two tiles. The holdout additionally requires the unindexed `bounded-streamlines-v1` curves table.

```sh
python benchmarks/winding/compare_schwarz_tiles.py --prepared "$PREPARED" --output route-results --schwarz-sweeps 1 4 8
python benchmarks/winding/schwarz_trace_holdout.py --prepared "$PREPARED" --output holdout-results --count 6 --seed 17
```

Both drivers accept `--require shape` or `--require absolute`. An explicit
requirement returns a nonzero exit status if any requested Schwarz sweep budget
or the merged tile field fails. The default records the shape comparison for
exploratory runs. Read the selected mode in `comparison.json` under `criteria`
and each route's `criterion` and `pass_numerical`.

Both modes require coverage of at least 99% of expected nodes and a relative
free-node residual of at most 0.01. The residual uses every stored fine voxel
and requires a positive norm for the reference RHS after eliminating the pin.

| Mode | Field-level check on covered expected nodes | Values used for the residual |
| --- | --- | --- |
| `shape` | Subtract the median difference to the reference and require p95 absolute error ≤ 0.01 turns. A constant offset passes this comparison. | Shift the entire field to the reference pin. |
| `absolute` | Require maximum absolute error ≤ 0.01 turns and raw pin error magnitude ≤ 0.01 turns. The pin check also applies when the pin lies outside the expected observations. | Keep the stored free-node values and substitute the prescribed pin. |

For exact claims about a saved field, use an
[independent certificate](../../lean-verification/README.md#certify-a-saved-field-against-independent-observations).

The surface reference must use the same world frame and CT metadata checksum as the prepared data. Set its signed wrap levels and phase anchor independently of the two predictions. Each sample records a physical XYZ position, unit normal and measured half-gap. The summary retains uncovered samples in the all-sample coverage and half-gap rates. Automatically traced curves evaluate consistency with a predictor that also informed the solve. A physical sheet-identity result requires independent annotations.

For the Paris4 CT case, [paris4_trace_case.py](paris4_trace_case.py) prepares the acquired CT crop, freezes the external trace selection in its native frame, and scores the same supported crossings across configurations. Each field uses its own level at the trace midpoint. The remaining vertices measure within-trace drift and nearest crossing distance along a CT-derived normal. Absolute wrap labels and annotated between-sheet gaps require separate evidence. Each command accepts a new output path.

The optional end-to-end surface control runs the actual CLI solve and merge on a volume with known planes. With the CLI on the same import path, run `python -m pytest -q benchmarks/winding/cli_surface_check.py`. The core-only suite exercises the independent distances, coverage and gauge calculations separately.
