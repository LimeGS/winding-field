# winding-field

[![Audit](https://github.com/LimeGS/winding-field/actions/workflows/ci.yml/badge.svg?branch=main&event=push)](https://github.com/LimeGS/winding-field/actions/workflows/ci.yml)
[![Lean numerical contracts](https://github.com/LimeGS/winding-field/actions/workflows/lean-pilot.yml/badge.svg?branch=main&event=push)](https://github.com/LimeGS/winding-field/actions/workflows/lean-pilot.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-blue)](pyproject.toml)
[![Release](https://img.shields.io/github/v/release/LimeGS/winding-field?include_prereleases)](https://github.com/LimeGS/winding-field/releases)

**Estimate the layer coordinate of a rolled papyrus scroll.**

`winding-field` estimates a *winding field* `W(x)` over a CT scan of a
[Herculaneum scroll](https://scrollprize.org). The goal is a field that stays
nearly constant along each papyrus sheet and rises by about one per sheet
crossed. The solver fits surface-orientation predictions and traced fibres.
Downstream tools can mesh its level surfaces, flatten them and compare their
geometry with the CT.

[![Six Paris4 winding levels: geometry, CT-textured surfaces and available continuous flattened CT diagnostics](assets/paris4-six-surfaces-preview.jpg)](assets/paris4-six-surfaces.png)

*Paris4 six-surface diagnostics. The continuous flattened surface at W = −120
is unavailable; masked and unmapped areas remain blank. Physical sheet identity
is unverified. [Image attribution and terms](DATA.md#readme-illustrations).*

## Where it fits

```text
CT scan ──► surface predictions + traced fibres ──► winding-field (this repo) ──► W(x)
                                                                                   │
                       meshes and flattened CT ◄──────── winding-field-cli ◄─────┘
```

This repository is the **numerical core**: the field solver, block-wise solves with
resumable storage, fibre constraints, and a reproducible evaluator.
The end-to-end command line (from CT to meshes and flattened CT) lives in
[`winding-field-cli`](https://github.com/LimeGS/winding-field-cli).

> **Status: research software.** Numerical convergence and CT overlays do not prove
> physical sheet identity; results are diagnostics, not validated readings. See
> [Method](docs/METHOD.md) for what is solved and what remains open, and
> [Results](docs/RESULTS.md) for the recorded Paris4 fine-grid measurement.

## Quick start

Python 3.11 through 3.14 on Linux or macOS (CUDA optional).

```bash
git clone https://github.com/LimeGS/winding-field.git
cd winding-field
python3.11 -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[test,dev]"
python -I examples/minimal_field.py
```

Expected output, a solved synthetic ramp:

```text
converged: True
field[0,0,:]: [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
```

Optional extras include `data` (Zarr), `amg` (PyAMG), `fused` (Triton on Linux),
`test`, `dev` and `all` (runtime and test extras).

## Use it

| I want to… | Start here |
|---|---|
| Solve a field from arrays (NumPy or PyTorch) | [`field_solver.solve_field`](src/field_solver.py); arrays are ZYX, coordinates and gradients XYZ |
| Solve large volumes block by block, with resume | [`block_solver.solve_blocks`](src/block_solver.py), [`field_store.BlockStore`](src/field_store.py), [fibre constraints](src/constraint_templates.py); see [Large volumes](#large-volumes) |
| Size a run to the host's RAM | [`field_memory.plan_memory`](src/field_memory.py) |
| Build a field from my own data | [Dataset configuration](DATASET.md) and `tools/run_coherence.py` |
| Certify a saved field against independent observations | [Lean verification](lean-verification/README.md#certify-a-saved-field-against-independent-observations) |
| Score a saved field against a frozen case | [Benchmark guide](benchmarks/winding/README.md) |
| Get meshes, renders or flattened CT | [`winding-field-cli` workflows](https://github.com/LimeGS/winding-field-cli) |

Offline demos, no scan, GPU or network needed (use a new output directory each time):

```bash
python examples/build_demo.py --output /tmp/winding-build-demo          # dataset JSON → B2 field → analytic check
python examples/benchmark_demo.py --output /tmp/winding-benchmark-demo  # synthetic case → real evaluator
```

The benchmark demo ends with **6/6 fibre pairs covered, 3/3 separation pairs correct
and 0/3 for both collapse controls**; the numbers illustrate the interface, not
real scroll performance.

<details>
<summary>Building from your own data and evaluating candidates</summary>

```bash
python tools/run_coherence.py global \
  --config /path/to/my-scroll.json --output /path/to/new-field
```

The default global method is B2; use `--stages` for other implemented variants.
The JSON selects the AFV, observation sources, coordinate transform, reconstruction
grid, fixed calibration and solver settings; relative paths resolve from the JSON
file. There is no scan-name registry, implicit AFV, machine-directory search or
inferred `/4` conversion. See the [configuration guide](DATASET.md) and the
[editable example](examples/dataset.example.json).

The generic solver uses fixed values, reference penalties or constraint rows
to set the absolute field level. When a gauge must be chosen, the built-in
row solver pins node zero only if a uniform shift leaves the stored constraints
invariant. If a nonzero response is too small to resolve at the selected
precision, the solve raises an error. The receipt records the chosen `gauge`.
An optional `field_atol` bounds the algebraic error for that problem. [Derivation and assumptions](docs/METHOD.md#algebraic-accuracy-in-field-units)
Black pixels on an arbitrary crop boundary are **not** automatically exterior
evidence: supply a hash-bound fixed cache or explicitly identified exterior faces
when that boundary condition is justified.

Producer and evaluator communicate only through saved artifacts:

```text
observations + constraints → producer → field.npy + metadata + optional support
                                          ↓
                              frozen case + evaluator → metrics, controls, hashes
```

```bash
python benchmarks/winding/evaluate.py \
  --case "$CASE" --field "$FIELD" --metadata "$METADATA" --output "$NEW_RUN"
```

The evaluator imports neither the solver nor PyTorch. Use `--check-only` with a
separate new output directory for preflight. New cases declare the frame, physical
units and native-to-world transform. Historical cases missing that geometry need
an explicit `--config`. All/reserved populations, unavailable denominators and
separation/collapse controls stay explicit; missing human references are reported as
not evaluated. Matched CT/winding pictures come from `winding-field ct-visuals` in
the CLI.

</details>

[![Paris4 CT in XY, XZ and YZ views beside global B2 and fine-candidate winding contours](assets/ct-winding-preview.jpg)](assets/ct-winding.png)

*Earlier Paris4 CT/winding overlay: CT at 9.6 µm/pixel, the global B2 field at
307.2 µm and a local fine pilot at 19.2 µm. This illustration is separate from
the [fine-band measurement](docs/RESULTS.md).
[Image attribution and terms](DATA.md#readme-illustrations).*

## Large volumes

For volumes that exceed the memory of a monolithic solve, `solve_blocks`
solves overlapping crops and persists only each owned core. The options below
affect memory use, update order or numerical work per sweep.

| Option | What it does |
|---|---|
| `preconditioner="amg"` | Smoothed-aggregation algebraic multigrid ([`field_amg.py`](src/field_amg.py)) instead of the default Jacobi. Torch setup can fall back to the host. The lower-level `setup="pyamg"` needs the `amg` extra. A run cannot change preconditioners on resume. |
| `solve_blocks(coarse_factor=k)` | Two-level multiplicative Schwarz. Each sweep starts by restricting the global residual and solving one in-memory Galerkin coarse system ([`field_block_coarse.py`](src/field_block_coarse.py)). The correction is prolonged to the owned free nodes. Requires full block coverage. |
| `solve_blocks(checkpoint="sweep")` | Keeps committed cores in RAM, publishes each completed sweep in the background and flushes pending work on a controlled stop. After an abrupt interruption, resume uses the last published checkpoint. The default `"block"` publishes after each core. |
| `solve_blocks(colours=8)` | Enables colour batches and optional parallel local solves. With the decoded energy guard active, coupled cores within a colour are solved sequentially. Requires sweep checkpoints and `halo <= chunk`. |
| `field_memory.plan_memory(shape, chunk, halo)` | Picks the `disk`, `field` or `all` tier from the memory available at start (cgroup limits included) and returns the cache budgets and checkpoint mode for it. Set `wide_anchor_chunks=None` when dense anchors or an active local energy guard can require lossless storage on any core. |
| [`field_schwarz.solve_schwarz`](src/field_schwarz.py) | In-memory FP64 Schwarz with a flexible-CG outer iteration. Accepts nodal pairs and hard anchors. Retaining each tile's prepared solver trades memory for reuse. |

Use CPU or CUDA (`device="cuda"`) for the core block solver. Its terminal
status `SWEEP_BUDGET_REACHED` records that the requested sweeps finished.
For a full domain with built-in stencil constraints or no constraint rows,
`verify_final_residual=True` checks the free-node equations and hard anchors
on the decoded checkpoint. Inspect `global_converged` and `final_residual`
in the returned receipt. The check is off by default and reports unavailable
for partial orders and custom constraint providers. See the
[migration guide](docs/MIGRATION.md#resuming-a-block-checkpoint) before resuming
an older run.

## Numerical verification

Lean proves exact-arithmetic properties of the model, including the equality of
owned and global residuals, the effect of exterior anchors and consensus
observations, and energy nonincrease for guarded steps under their stated
conditions. Python bridge tests compare selected cases with the implementation.

The checker can also certify a saved result against an independently supplied
numerical problem, either exactly or under a requested error budget.
For independent quadratic rows, the per-owner verifier checks the saved
values against one set of global equations. It proves global minimality after
checking that the owners cover every node exactly once. Other objectives and
formats support different properties.
Validating the selected observations, CT calibration and physical sheet
identity requires separate evidence. See the [coverage table](lean-verification/COVERAGE.md)
and the [installed verifier instructions](lean-verification/README.md#installed-verifier).

## Documentation

- [Method and glossary](docs/METHOD.md): what a winding field is and the open problems.
- [Results](docs/RESULTS.md): recorded Paris4 fine-grid drift measurement.
- [All documentation](docs/README.md), including data terms, checkpoint migration and
  developer notes.

## Repository layout

| Path | Contents |
|---|---|
| `src/` | Solver, constraints, physical grids, bounded storage and block execution, observation preparation, references, topology, data adapters |
| `benchmarks/winding/` | Artifact evaluator, metrics, independent interpolation and tests |
| `tools/` | Field-construction research runners, error auditing, `verify.py` |
| `examples/` | Offline demos and editable dataset configurations |
| `tests/` | Synthetic unit, integration and regression tests |
| `lean-verification/` | Lean proofs, executable comparisons and saved-field checker |
| `docs/` | Method, results, migration and developer notes |

## Development

```bash
python -m pytest -q --cov=src --cov-report=term-missing
ruff format --check . && ruff check . && mypy
python tools/verify.py   # API, golden outputs and resume vs main; see REVIEW.md
```

CI enforces 90% statement coverage over `src/` and runs the base branch's verifier.
GitHub requires the `proofs-and-bridges` job before merging into `main`. It builds
the Lean proofs, audits their axioms, compares selected numerical cases on CPU
and tests certification from the installed wheel and sdist. See
[Contributing](CONTRIBUTING.md#packaging-and-compatibility) for local checks and
the [developer notes](docs/dev/README.md) for throughput measurements.

Changes are listed in the [changelog](CHANGELOG.md).

## Contributing and data

Contributions are welcome: read [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md). Real CT, AFVs, model weights, coordinate
annotations and evaluation runs are external; the two README illustrations are the
only included CT-derived images. Follow [DATA.md](DATA.md) for data handling and
external terms; the [MIT license](LICENSE) covers repository-authored code, not
external assets. Report vulnerabilities as described in [SECURITY.md](SECURITY.md).
Maintenance is best-effort, with no release cadence or support SLA.

## Related projects

Part of the LimeGS toolchain for the [Vesuvius Challenge](https://scrollprize.org):

- [winding-field-cli](https://github.com/LimeGS/winding-field-cli): end-to-end CLI from CT to fibres, winding field, meshes and flattened charts.
- [winding-field-studio](https://github.com/LimeGS/winding-field-studio) (private): web UI, API and MCP tools for planning and monitoring CLI workflows.
- [ink-sdk](https://github.com/LimeGS/ink-sdk): standalone ink inference on surface volumes, or on tifxyz meshes plus CT.
- [helena-framework](https://github.com/LimeGS/helena-framework): reproducible, auditable orchestration of the volume → surface → ink → page pipeline.
- [herculaneum-legibility-index](https://github.com/LimeGS/herculaneum-legibility-index) (private): legibility triage over the official ink maps.
- [herculaneum-legibility-v5](https://github.com/LimeGS/herculaneum-legibility-v5) (private): corrected-label retraining of the legibility classifier.
- [vesuvius-rag-chat](https://github.com/LimeGS/vesuvius-rag-chat): search the Discord research archive from a web chat or an AI agent.

## Citation

If you use this work, please cite it with the metadata in [CITATION.cff](CITATION.cff) (GitHub's **Cite this repository** button reads it).
