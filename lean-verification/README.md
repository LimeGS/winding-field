# Numerical contracts in Lean

The Lean 4.19 project checks the fibre selector, two-level Schwarz calculations and exact optimality certificates. Each proof operates on exact arithmetic.

| Contract | What the kernel checks | Model |
|---|---|---|
| Fibre pair selection | Binary search and rank lookup reproduce the dense row-major enumeration for the same ranks and a predicate monotone within each row. | [Proof and source correspondence](FIBRE_SELECTOR.md) |
| Galerkin operator | Nearest-neighbour grid edges match global assembly from crop-only reads under `halo ≥ 1` (`CropCoversOwnedStencils`); arbitrary-range pair rows match via explicit exterior free/fixed reads; `halo = 0` drops cross-face couplings (`halo_zero_drops_coupling`). The matrix is symmetric. | [Galerkin](WindingPilot/Galerkin.lean) |
| Anchored residual and coarse right-hand side | Each owned free node has the global residual. Summing over the owners gives the projected right-hand side and the squared norm, including the fixed reference used across sweeps. | [Residual](WindingPilot/Residual.lean) |
| Grouped consensus | Restricting a complete group preserves its centered residuals, local normal equations, centered energy, and rank-1 coarse Galerkin assembly (`assembledGalerkin_eq_global`, `globalGalerkin_rank_one`, `assembledGalerkin_symmetric`) when exterior contributions are handled via targets or exterior reads. | [Consensus](WindingPilot/Consensus.lean) |
| Local and coarse energy steps | The guarded step applied to one committed direction has nonincreasing energy. The proof gives the interaction term for two directions taken from the same field. | [Energy](WindingPilot/Energy.lean) |
| Exact optimality | A feasible rational field whose weighted normal equations vanish on the free nodes minimizes the affine least-squares objective over every feasible rational field. A positive-weight observation that distinguishes two candidates gives strict inequality. The result also covers complete consensus groups. | [Optimality](WindingPilot/Optimality.lean) |
| Objective error budget | A feasible candidate, an equilibrated row witness and a rational budget yield a checkable upper bound on the candidate’s excess energy over every feasible rational field. | [Dual bound](WindingPilot/DualBound.lean) |
| Resistance error bound | A valid rooted spanning forest (`RowTree`, `StepTree`) with positive integer step resistances and per-owner partitioned free residual sums certifies feasibility, stationary uniqueness, and a `sqrt`-free L∞ error bound (`WithinFieldBudget`) without an external minimizer witness. | [Resistance](WindingPilot/Resistance.lean) |

## Declaration breakdown and runtime trust boundary

`scripts/check_axioms.py` audits **280** named `theorem`/`lemma` declarations across `WindingPilot/*.lean` (`propext`, `Classical.choice`, `Quot.sound` only; zero `sorry`/`axiom`/`opaque`), alongside **13** non-theorem `example` regression vectors in [`Examples.lean`](WindingPilot/Examples.lean):

| Role | Count | Modules & Scope |
|---|---|---|
| Core solver & field-certificate contracts | **64** | Primary end-to-end theorems across `Galerkin` (`7`, incl. `cropAssembled_eq_global`, `assembled_eq_global`, `assembled_symmetric`, `halo_zero_drops_coupling`), `Residual` (`7`), `Consensus` (`9`, incl. `assembledGalerkin_eq_global`, `globalGalerkin_rank_one`, `assembledGalerkin_symmetric`), `Schwarz` (`3`), `Energy` (`8`), `GroupedEnergy` (`3`), `Optimality` (`6`, incl. `stationary_global_minimum`), `DualBound` (`5`), `Owned` (`4`, incl. `minimum_of_owned`, `checkOwners_sound`, `ownerResidualSq_sound`, `ownersResidualSq_global`), `Resistance` (`5`: `feasible_of_validSteps`, `stationary_unique`, `path_displacement_bound`, `resistance_enclosure`, `checkResistanceOwners_sound`), `ResidualAccuracy` (`3`), `Robust` (`2`), `Arrival` (`2`). |
| Supporting algebraic, sum & structure lemmas | **161** | Reusable `total_*` list-sum/permutation lemmas, Cauchy–Schwarz & weighted path inequalities, common-denominator clearing, nonnegativity, and `Std.TreeMap` / `FieldValues` / `RowTree` / `StepTree` lookup invariants across the same 13 modules (built over Lean `Std` without Mathlib). |
| Fibre-pair preprocessing & unranking | **55** | Triangular lower-bound unranking, rank injectivity, and deterministic greedy selection across `Core` (`20`), `Properties` (`21`), `Search` (`4`), and `Unrank` (`10`). |
| Concrete unit-test vectors (excluded from count) | **0** *(13 `example` checks)* | [`Examples.lean`](WindingPilot/Examples.lean) checks fixed binary inputs at compile time (`lake build`) as `example` declarations so test vectors do not inflate the `280` audited theorem count. |

**Online solver vs. offline Lean verifier:**
* **Production solver runtime ([`src/field_accuracy.py`](../src/field_accuracy.py)):** Checks convergence and per-run field accuracy online on full GPU/FP32 solves via outward-rounded IEEE-754 `float64` interval arithmetic over the discrete operator, Laplacian stiffness spectral bounds, and `_field_error_factor`. It does **not** invoke Lean at solver runtime.
* **Offline exact verifier (`scripts/certify_field.py` / `python -m field_certification`):** Re-checks a saved problem specification and candidate field (small-to-medium regression volumes or partitioned owned blocks via `--block-nodes`, including `exact_minimum` and `resistance_max_error_turns`) by quantizing to exact rationals and emitting a self-contained Lean 4 proof checked cleanly by `lake` and `scripts/check_axioms.py`.

## Schwarz operator

Let `C[r,i]` be the signed coefficient on fine node `i` for row `r`, and `w[r]` its weight. For a grid edge the coefficients are +1 and −1, and the weight is the mean of the two node weights. A fibre pair contributes the difference of its two interpolation stencils. Let `P` be the prolongator from coarse to fine nodes. Define `Q[i,a]` as `P[i,a]` for a free node and zero for a prescribed node. The values prescribed by the anchors belong to the right-hand side. Their mask determines which rows of `P` contribute to the matrix.

* `globalEntry` constructs the fine entries from all rows and evaluates the dense product `Qᵀ (Cᵀ diag(w) C) Q`.
* `cropAssembledEntry` reads only within each block’s crop (`b.inCrop`), matching production’s finite crop buffer. `cropAssembled_eq_global` proves it equals `globalEntry` when `CropCoversOwnedStencils` holds (`halo ≥ 1` for grid edges so any stencil touching an owned node stays inside that block’s crop) and blocks partition the fine nodes. `halo_zero_drops_coupling` gives an explicit 2-node counterexample where `halo = 0` drops cross-block coarse couplings.
* `assembledEntry` splits nearest-neighbour `gridStencils` (evaluated purely via `cropAssembledEntry` under `CropCoversOwnedStencils`) from arbitrary-range fibre-pair `stencils` (evaluated via `exteriorAssembledEntry`, reading the crop plus explicit exterior **free** coefficients while zeroing exterior **fixed** nodes).
* `assembled_eq_global` and `assembled_symmetric` prove exact equality with `globalEntry` and symmetry before the solver filters weakly supported coarse nodes or explicitly symmetrizes the matrix.
* `global_scaled` proves the common-denominator scaling law. Multiplying all weights by `s_w`, all row coefficients by `s_c` and all prolongation coefficients by `s_p` multiplies each entry by `s_w (s_c s_p)²`. This lets the bridge compare exact integer numerators for small rational problems.

The formal domain is unbounded integers with the common-denominator interpretation above. The correspondence with Python is tested on raw `COARSE_OPERATOR.npz` checkpoints from [solve_blocks](../src/block_solver.py), separating nearest-neighbour grid edges (`grid_rows`, checked for `halo ≥ 1`) from interpolated fibre pairs (`rows`). The fixtures verify a fixed exterior endpoint, a free exterior endpoint, two ownership partitions, a short final coarse interval, crop-only `halo = 1` vs. dropped-coupling `halo = 0`, and an interior fine node interpolating all eight coarse corners.

## Anchored residual and sweep denominator

For a physical field `x`, the fine residual on free nodes is `r(x) = Cᵀ diag(w) (t − Cx)`. Prescribed nodes have zero residual. An independent row restricts to the crop with target `t − C_out x_out`. For an owned node, every row omitted because it has no stencil coefficient in the crop has zero coefficient at that node. When each owned node lies in its crop and the owned lists partition the fine nodes, summing `Qᵀr(x)` and summing the squared residual over owners recover the respective global quantities. Updating the field by one masked prolongator column subtracts the corresponding Galerkin column from the coarse right-hand side. [Residual theorems](WindingPilot/Residual.lean)

The sweep model reads the prescribed value at every fixed node, including exterior anchors. It reads the stored value at a committed free node and adds the pending coarse correction at a free node awaiting its write. Materializing that correction and clearing the pending flag preserves the physical field. The relative residual uses `‖r(x)‖ / ‖r(x_ref)‖`, where `x_ref` is zero on free nodes and equals the prescribed values on fixed nodes. Lean proves both squared sums and the reference sum's independence from block partition, visit state and iterate. The runner takes square roots, saves the reference norm for later sweeps and resumes, and records `relative_residual = None` (JSON `null`) when the reference norm is zero. [Sweep implementation](../src/block_solver.py)

For independent rows mixed with complete consensus groups, each group's normal equation enters the residual with the opposite sign. The model first combines all contributions at each free node using a common positive denominator `K`, then squares the result. This includes cross terms between groups and independent observations. The squared norm has denominator `K²` for the current field and the reference. The partition and sweep-state results apply to this mixture as well. [Mixed Schwarz residual](WindingPilot/Schwarz.lean)

## Grouped consensus

For one group, let `d_s = C_s x − t_s`, `W = Σ w_s` and, when `W > 0`, `μ = Σ w_s d_s / W`. The group normal equation uses `Cᵀ diag(w) (d − μ)`. This is the sign convention for matvec minus rhs. The local model computes matvec and rhs separately after shifting each target by its exterior stencil contribution. If the crop touches a group, its complete list of samples and their weights must participate in the mean. A sample with zero interior coefficients can still affect every interior equation through its target and weight. A group whose coefficients all vanish at a given column contributes zero there. A kernel-checked example gives −3 at an interior column with the complete group and 0 after dropping its exterior sample. [Consensus proof](WindingPilot/Consensus.lean) · [Restriction in the core](../src/constraint_templates.py)

For positive mass the proof represents each centered residual and normal equation by its numerator over `W`. It proves that the physical energy `Σ w_s (d_s − μ)²` is the sum of `w_s w_t (d_s − d_t)²` over **ordered** pairs divided by `2W`, and that its coarse Galerkin operator `W Qᵀ Cᵀ (diag(w) − w wᵀ / W) C Q` matches across block-owned assembly (`assembledGalerkin_eq_global`), equals a difference of a positive diagonal term and a rank-1 coupling (`globalGalerkin_rank_one`), and is symmetric (`assembledGalerkin_symmetric`). The stored exact centered-energy numerator therefore has denominator `W²`. The model gives an empty or all-zero-weight group denominator one, mean zero, its original unweighted deviations, zero normal equation and energy, and zero Galerkin matrix. The result applies separately to each complete group with fixed nonnegative weights. Recomputing robust weights changes the objective. [Centered energy, coarse Galerkin, and zero-mass theorems](WindingPilot/Consensus.lean)

## Conditional energy decrease

For a weighted least-squares objective `E(x) = Σ w_s (t_s − C_s x)²` and a proposed direction `d`, set `g = dᵀr(x)` and `c = dᵀAd`. The exact change is `E(x + a d) − E(x) = a² c − 2 a g`. The local direction keeps only owned free components of the crop update. With positive curvature the local guard accepts the full step if `2g ≥ c`, including equality. Otherwise it uses `max(0, g/c)`. The coarse direction is the masked prolongation of the proposed coarse correction, with step `clamp(g/c, 0, 1)`. Both rules return zero for nonpositive curvature. The kernel checks nonincrease for the direction and field used to compute these quantities. For a rational step `a = n/d`, the reported post-step energy numerator has denominator `d²`. [Energy theorems](WindingPilot/Energy.lean)

Two simultaneous updates computed from a shared field have an additional term `2 uᵀAv`. The batch theorem gives nonincrease if each individual update is nonincreasing and the coupling is nonpositive. The coupling vanishes if each observation row sees at most one of the two updates. Disjoint ownership alone leaves open the possibility of a pair crossing cores. In the verified two-node example, either accepted full step lowers energy from 4 to 1, while applying both raises it to 16. With `local_step=True`, the production runner checks the decoded core at every halo width, even when the solver returned its starting values. The default `"auto"` activates on a coarse residual increase when `halo > 1`. The preliminary line search for a wide halo uses the floating-point crop residuals. A separate outward-rounded CPU check uses the decoded endpoints and the original grid and stencil rows, including exterior slots and complete consensus groups. It tries the ordinary codec, then an exact encoding of the proposal. If neither passes, it preserves the feasible baseline exactly. A callback supplies its own conditional rows. The baseline includes prescribed anchors and any pending coarse correction. The coarse step is evaluated separately, and changes between partially materialized checkpoints can include both steps. Convergence of arbitrary sweeps and energy behavior with a disabled guard are outside that result. [Batch identity and example](WindingPilot/Energy.lean)

For a mixture of independent observations and several consensus groups, the model centers each group’s stencil coefficients **and** targets and then puts all rows in the same units. Let `K` be the product of the positive group denominators. Independent rows scale by `K`. Group `g` scales its centered numerators by `K / D_g`. Every contribution then has common energy denominator `K²`. The local and coarse nonincrease corollaries cover this mixed objective, and multiplying gain and curvature by the same positive integer preserves the rational step. The common product is a device for the proof. Production can compute each group mean directly. [Mixed energy and step invariance](WindingPilot/GroupedEnergy.lean)

## Numerical correspondence

A two-node bridge saves and reloads binary64 solver results with both hard anchors
and absolute observations. In this fixture Lean decodes the persisted words and checks
exact optimality for representable minimizers and an absolute energy gap of at most
10⁻²⁸ for a free-node minimizer of 5/3. Moving that node by one turn fails the gap
check. The general certificate generator described below decodes NPY in Python.
[Saved-field test](bridge/test_saved_optimality_bridge.py)

The kernel uses exact integers with denominators cleared. The Python bridge compares finite cases for NumPy fibre selection, raw FP64 Galerkin assembly, residuals, group restriction and the runner’s committed local and coarse energy steps. The restart test kills a solver subprocess under block and sweep checkpoints and compares the resumed and uninterrupted fields, chunk hashes and residual histories for FP32 and FP64 local solves. [Residual and consensus tests](bridge/test_residual_consensus_bridge.py) · [Energy-step tests](bridge/test_committed_energy_bridge.py) · [Restart test](../tests/test_schwarz_restart_contract.py)

The end-to-end precision benchmark compares the production runner against an independent dense FP64 reference on a small anchored 3D problem with crossing pairs. It measures free residual and field error with explicit tolerances, and it can run on CPU or CUDA. Device rounding, checkpoint storage precision and convergence rates require measurements on the implementation. [Bridge tests](bridge/) · [Precision benchmark](../benchmarks/winding/schwarz_precision.py)

## Run from the repository root

Install the core test dependencies for this checkout (Python 3.11 through 3.14)
and make `lake` available through [Elan](https://github.com/leanprover/elan).
Elan selects Lean 4.19.0 from [lean-toolchain](lean-toolchain). The proof
project uses Lean's standard library.

```sh
python -m pip install -e '.[test]'
(cd lean-verification && lake --wfail build)
python lean-verification/scripts/check_axioms.py
python -m pytest -q lean-verification/bridge tests/test_fibre_selection.py tests/test_schwarz_restart_contract.py
```

This is the local proof and bridge check. The required
[GitHub Actions workflow](../.github/workflows/lean-pilot.yml) also checks
exterior residuals, compares CPU precision against the reference, and runs
the verifier from both installed distribution formats outside the checkout.

The audit inventories named theorems and lemmas in `WindingPilot/*.lean`. It checks
their transitive axioms against `propext`, `Classical.choice` and `Quot.sound`.
Generated field proofs are checked on each verifier invocation.

For the raw Galerkin matrix, each JSONL input line to `lean-verification/.lake/build/bin/galerkin_bridge` supplies `blocks` and `crops` (lists of fine-node ids), `free` (a Boolean mask), optional `grid_weights` and `grid_rows` (nearest-neighbour grid stencil edges requiring `halo ≥ 1` on `crops`), `weights` and `rows` (arbitrary-range pair rows or fallback rows), and `prolongation` (one vector per fine node). Its output contains the integer matrices `global`, `assembled` (two-part assembly using crop-only reads for `grid_rows` and exterior reads for `rows`), and `cropOnly` (crop-only assembly across all rows).

For example, fine node 1 is fixed in the following two-node grid. Both `global` and `assembled` give `[[3]]` (`cropOnly` omits the cross-block coupling when `rows` spans outside crops at `halo = 0`, whereas passing the edge in `grid_rows` rejects `halo < 1`).

```json
{"blocks":[[0],[1]],"crops":[[0],[1]],"free":[true,false],"grid_weights":[],"grid_rows":[],"weights":[3],"rows":[[1,-1]],"prolongation":[[1],[1]]}
```

The same executable accepts a `contract` field for the other Schwarz calculations. The mixed modes accept a `groups` label per row. Use `-1` for an independent observation and any nonnegative integer, including zero, for a consensus group. Mixed inputs require nonnegative weights. Each mode also reads per-row `targets` and per-node `prescribed`, `stored`, `correction` and `pending`.

| Contract | Additional input | Output |
|---|---|---|
| `residual` | Independent rows | Physical field, global and owned residuals, projected rhs, current and reference squared norms |
| `mixed-residual` | `groups` | Physical field, global and owned residual numerators, `den`, current and reference squared-norm numerators over `den²` |
| `consensus` | One complete group with nonnegative weights | Numerators of global and owned normal equations and their common denominator |
| `consensus-galerkin` | Nonnegative `weights` and `rows` (no targets) | Common group denominator `den`, exact global and block-assembled coarse Galerkin numerators over `den` |
| `energy-local` | `activeBlock`, fine-node `direction` and optional `groups` | Committed direction, gain, curvature, rational step, initial energy and post-step numerator |
| `energy-coarse` | `coarseCorrection` and optional `groups` | Prolonged direction and the same energy quantities |

Both energy modes accept the same group labels as `mixed-residual` (`-1` for an independent row, nonnegative labels for consensus groups). When `groups` is present, the result includes `energyScale`, the square of the product of the group denominators. Divide `before`, `gain` and `curvature` by this scale to recover their physical values. The `step` pair is the step numerator and denominator. The physical post-step energy equals `afterNumerator / (energyScale × step[1]²)`. Omit `groups` for independent rows with implicit scale 1.

## Certify a saved field against independent observations

For a small regression volume, give the verifier a problem written from the input measurements
and an FP32 or FP64 NPY produced by any solver. From the repository root run:

```sh
(cd lean-verification && lake --wfail build)
python lean-verification/scripts/certify_field.py problem.json field.npy --proof result.lean
```

For a runnable example, assume independent observations that the difference
between two adjacent nodes is zero and the second node equals 2. The exact
solution is `[2, 2]`. With an [installed verifier](#installed-verifier) or
the built editable checkout, run:

```sh
python - <<'PY'
import hashlib, json, subprocess, sys, tempfile
from pathlib import Path
import numpy as np

problem = {"shape_zyx": [1, 1, 2], "anchors": [], "observations": [
    {"terms": [[0, -1], [1, 1]], "target": 0, "weight": 1},
    {"terms": [[1, 1]], "target": 2, "weight": 1},
]}
with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    spec = root / "problem.json"
    spec.write_text(json.dumps(problem))
    request = {"version": 1, "property": "exact_minimum",
               "spec_sha256": hashlib.sha256(spec.read_bytes()).hexdigest()}
    (root / "request.json").write_text(json.dumps(request))
    for candidate, expected in [([2., 2.], True), ([2., 3.], False)]:
        np.save(root / "field.npy", np.array(candidate).reshape(1, 1, 2))
        run = subprocess.run([sys.executable, "-m", "field_certification",
                              "problem.json", "field.npy", "--request", "request.json"],
                             cwd=root, capture_output=True, text=True)
        if run.returncode != int(not expected) or json.loads(run.stdout)["certified"] != expected:
            raise RuntimeError(run.stdout + run.stderr)
        print(candidate, "certified =", expected)
PY
```

The two lines end in `True` and `False`, respectively. Each observation row
uses flat C-order ZYX node indices, signed coefficients, a target and a
nonnegative weight.

Use integers or rational strings (e.g. `"3/8"`) for measured quantities, and
`[node,value]` entries for hard anchors. Optional `sources` entries bind supporting files by
`path` relative to the spec and `sha256`. The tool checks candidate dimensions, covers every
node exactly once and decodes the sign, significand and exponent from each
stored FP32 or FP64 bit pattern. This preserves subnormal NPY values even
when the host flushes subnormal arithmetic to zero. Checkpoint decoding and
native AFV validation use host arithmetic and require gradual underflow and
round-to-nearest-even. The checker rejects these inputs if the host is in
an incompatible mode. By default the checker verifies global optimality. For a bound on absolute excess weighted energy, supply
`--budget 1/1000000 --witness flux.json`, where the witness is a list of exact values in
observation units, one per independent row in the same order. The weighted
witness must balance on free nodes. Duplicate observations require equal
witness values.
The zero witness is always balanced and gives a loose upper bound equal to the candidate energy.
The kernel checks the generated integer problem. Clearing denominators scales the budget by
the same factor as the objective. The receipt binds the field, problem and generated proof by
SHA-256; rejection returns a nonzero exit code. The JSON/NPY translation is part of the
trusted bridge. This tool checks supplied affine observations. It cannot infer input
completeness, CT calibration or anatomical sheet identity from their hashes.

Exact optimality allows multiple solutions. For example, with two free nodes
and only the equation `x₁ − x₀ = 1`, both `[0, 1]` and `[100, 101]` are exact
minimizers. A field-level guarantee needs an independently justified gauge
or a stated comparison to a particular minimizer.

### Pin the request and check the maximum field error

Use `--request request.json` to pin the SHA-256 of the independently supplied
problem. A request with property `exact_minimum` needs version 1 and
`spec_sha256`. For a nodewise budget, use:

```json
{"version":1,"spec_sha256":"<digest>","property":"max_error_turns","tolerance":"1/100","raw_units_per_turn":"3/2"}
```

Supply `--optimum optimum.json` with one exact rational value per node in flat
ZYX order, or let the checker propose one by rational elimination for up to 256
nodes. The limit bounds the cost of witness generation. Lean checks the witness as a global minimizer and checks every
decoded candidate value against it in the requested units. For objectives
with multiple minimizers this certifies distance to the supplied minimizer.
The version-1 request pins the problem and tolerance. It has no field for
the minimizer's digest. If a particular member of a nonunique solution
family matters, encode its gauge in the independent problem or independently
pin the witness and compare its hash to the receipt's `optimum_sha256`.
The trusted request must come from the consumer or an independently frozen
test. Use `--request-sha256` when the expected request digest is available
separately.

With a versioned request, the field argument accepts an NPY or a BlockStore
directory. For a checkpoint the checker holds the writer lease during
decoding, requires every owned chunk, and records the checkpoint manifest
digest. Its field digest identifies the canonical NPY encoding of the decoded
snapshot. The core codec is a trusted reader and decodes one chunk at a time
into a temporary, memory-mapped NPY. This checks the stored numerical field
over the full rectangular grid. For an in-progress Schwarz sweep, it checks
the values already written to the chunks. The residual theorem's virtual
iterate can also include a coarse correction awaiting its write. Observed
support and the solver's sweep status are separate properties. For a bare NPY or BlockStore, grid placement
and units come from the independent specification. A CLI merge directory
additionally binds its published geometry as described below.
The nodewise error check still builds a
whole-volume proof model. Exact independent quadratic rows can use the
[owner mode](#owner-proofs-and-configured-publication).

Quadratic observations can include a nonnegative integer `group`. The
checker expands each complete group's weighted variance into rational pair
differences. The expanded problem is checked in Lean. The JSON translation
and group expansion are trusted, and the expansion targets small cases.
The legacy dual witness format still requires independent rows.

### Independent grid inputs and publication

A versioned quadratic or robust problem may supply `grid` with exact
`spacing_xyz`, optional `origin_xyz`, and `target` and `weights` operands.
Each operand supplies a relative NPY `path` and its `sha256`. Targets must be
finite FP32 or FP64 arrays of shape `(Z,Y,X,3)` with XYZ components. Weights
must be finite, strictly positive FP32 or FP64 arrays of shape `(Z,Y,X)`. The checker
rebuilds the adjacent-node rows from the original nodal values, before solver
casts. An optional `fibres` list declares `to_xyz` and optional `from_xyz`
endpoints with `target` and `weight`. The checker builds exact trilinear
coefficients, including node and boundary cases. Additional explicit
`observations` are allowed. Nodal target and weight maps are supplied
inputs. Optional `grid.ct` and `grid.afv` reconstruct the limited anchor and
fibre constraints described below.

Pass `--request-sha256` from a trusted request and `--publish result.zip` to
create a bundle containing the field bytes (canonical decoded NPY for a
checkpoint), original specification and request, Lean source and receipt.
The verifier publishes the complete ZIP only when the kernel accepts.
Evidence files referenced by the specification remain external and hash-bound.

### Robust objective and arrival certificates

A `robust_energy_gap` request supplies a nonnegative `energy_budget` for
the unhalved objective. Add `loss` to each observation with value `square`,
`huber` (positive exact `delta`), or `lower_hinge`. Use `group` for shared
free centers on square or Huber rows. Pass `--optimum` with an exact
`reference` list and the `reference_centers` and `candidate_centers` objects
keyed by group ID. The proof checks joint stationarity of the reference and
bounds the candidate's profiled excess loss by checking its joint loss.

An `arrival_max_error` request supplies `tolerance` in arrival units.
Its problem declares `shape_zyx`, flat zero `seeds` in the common chart,
`rays` of the form `{"node": 1, "cost": "1/2", "slots": [[0, 1]]}`,
and optional flat common-chart `offsets`. Supply every independently
admissible ray after elimination of the self coefficient. The checker
finds candidate ranks and exact values and proves that each finite node has
an attained minimizing ray tree and that every other node lacks a finite
tree. The result bounds error in the persisted chart-local field after
accounting for offsets. Store NaN at each unreachable node and finite FP32
or FP64 values at reachable nodes. Cyclic minimizers without a finite ranked witness
can leave the check inconclusive. Ray construction from raw directors,
masks and CT is outside this certificate.

The coherence runner accepts an explicit
`--certificate-plan plans.json --certificate-output seals` pair. See
[configured publication](#owner-proofs-and-configured-publication) for the plan
format, which fields are required when the dataset pins the plan, and where
the runner publishes the receipts.

A `legacy_max_error_turns` request uses the same units and tolerance schema
as `max_error_turns` and requires a nodal `grid` specification. The independent
rows use the legacy sign convention. Lean checks the lower median of both
the delivered field and the reference in addition to their nodewise distance.

A `residual_max_error_turns` request also takes a joint `--optimum` object
with `radius` (one rational enclosure radius per node) and optional
`reference`. Lean computes the exact free residual and normal matrix. It
checks that each free row has a strictly positive radius and weighted
diagonal-dominance margin, that the margin encloses its residual, and that
its radius fits the field budget. The maximum-ratio argument bounds the
error against every feasible stationary solution. Hard anchors must match
exactly. The exact reference
supplies existence and can be generated by the small-volume solver. A
missing margin gives an inconclusive check. This is a sufficient condition
and the current executable checker still evaluates the finite matrix in
Lean, with the same small-volume memory model.

For declarations using exact native AFV knots, add a `grid.afv` entry with
`path`, `sha256`, rational `scale_xyz` and `offset_xyz`, and
`excluded_ids`. Each entry of `grid.fibres` then uses `fibre_id`,
`to_index` and optional `from_index` instead of explicit coordinates. The
verifier reads the hash-bound AFV through the core's AFV decoder. It
requires every fibre ID to have declared observations or an explicit
exclusion, and reconstructs the trilinear rows from the raw knots. The
request still supplies authoritative selection and exclusion decisions.
This path does not establish the production arclength selection rule.

A prealigned dense NPY CT may also supply hard anchors. Declare `grid.ct`
with a hash-bound `volume`, exact `black` intensity, explicit
`exterior_faces` such as `["x_min"]`, and the prescribed `anchor` value.
The checker derives hard rows exactly where the declared face is black.
Supply CT `origin_xyz` and `spacing_xyz` to independently sample a native
rectilinear NPY at the field coordinates using nearest neighbours. Raw CT
registration, prediction generation and remote or sharded volumes remain
outside this input format.

The field argument can point at the CLI's published merge directory
(`FIELD.json` and `field/CHECKPOINT.json`). Supply `geometry` in the
independent specification with `frame`, `origin_xyz`, `spacing_xyz`, and
`voxel_um`. The verifier binds the published frame, shape, checkpoint
digest and any requested turns calibration. A reported missing tile
prevents global certification. Invoke this check after the CLI finishes
the merge.

### Owner proofs and configured publication

For independently declared affine rows, use `--block-nodes N` with an
`exact_minimum` or `resistance_max_error_turns` request. The checker assigns consecutive flat ZYX indices to owners. A
`rows_file` object with `path` and `sha256` supplies NDJSON observations. It
enables owner mode, which defaults to 64 nodes per owner. An `exact_minimum`
request on more than 64 nodes also selects owner mode automatically when the
rows are independent and no single `--proof` file is requested; `resistance_max_error_turns`
always runs in owner mode without requiring an external minimizer witness (`--optimum` is rejected).

In `resistance_max_error_turns` mode, Python solves a `sqrt`-free integer-scaled
Dijkstra spanning forest over hard anchors, soft 1-node ground rows, and
positive-weight 2-node opposite-sign edges (`build_resistance_tree`), and evaluates
exact per-owner free residual sums `ownerResidualSq` (`WindingPilot/Owned.lean`)
alongside per-owner resistance sums `ownerRhoSum` (`WindingPilot/Resistance.lean`).
This certifies feasibility, stationary uniqueness, and a uniform L∞ error bound
(`WithinFieldBudget`) directly on FP32/FP64 NPY files or `BlockStore` checkpoints.

The ZIP contains three kinds of replayable Lean source.

- `FieldModel.lean` declares the original sparse affine rows, prescribed
  anchors and decoded candidate values (plus `RowTree`, `StepTree`, `rhoScale`,
  `rhoMax`, and `limit` for `resistance_max_error_turns`). Positive common denominators preserve
  the minimizers. Lean checks that every row index is in bounds and that the
  balanced lookup trees agree with the flattened row/value sequences.
- Each module in `owners/` imports that same model. For `exact_minimum`, Lean checks the prescribed
  value on each owned anchor and the global normal equation on each owned free
  node; for `resistance_max_error_turns`, Lean checks each owned spanning-forest
  step (`checkOwnerSteps`), `ownerResidualSq`, and `ownerRhoSum`.
- `GlobalMinimum.lean` (for `exact_minimum`) or `GlobalErrorBound.lean` (for `resistance_max_error_turns`) imports the owner proofs. Lean checks that the owned
  index lists concatenate to the entire volume exactly once, then proves global
  optimality ([`Owned`](WindingPilot/Owned.lean)) or feasibility, uniqueness, and
  `WithinFieldBudget` ([`Resistance`](WindingPilot/Resistance.lean)).

`owners.jsonl` lists the ranges and proof digests. The receipt records the
inventory, model and global-proof digests. For a pinned row stream the ZIP also
includes the frozen `observations.jsonl`. To replay the proofs, extract the ZIP
into a fresh directory. From the built Lean project, set `proofdir` to that
directory's absolute path and run:

```bash
set -e
export LEAN_PATH="$proofdir${LEAN_PATH:+:$LEAN_PATH}"
lake env lean --root="$proofdir" -DwarningAsError=true -o "$proofdir/FieldModel.olean" "$proofdir/FieldModel.lean"
for f in "$proofdir"/owners/*.lean; do
  lake env lean --root="$proofdir" -DwarningAsError=true -o "${f%.lean}.olean" "$f" || exit 1
done
# GlobalMinimum.lean for exact_minimum, or GlobalErrorBound.lean for resistance_max_error_turns
lake env lean --root="$proofdir" -DwarningAsError=true "$proofdir/GlobalMinimum.lean"
```

Python translates input files and exact rational scales into the shared Lean
declaration. It reads a frozen NDJSON stream in two passes, and memory-maps the
saved field. Lean loads a model containing every field value and sparse row.
Each owner scans the sparse rows once for incidence. It evaluates each incident
row against the shared field and accumulates nonzero weighted deviations into
a map of its owned coordinates. The number of scans grows with the number of
owners. The verified balanced tree avoids linear searches for candidate and
anchor values. This route has no volume-independent memory or production
runtime bound. A `grid` declaration expands its nodal operands into
rows in memory before translation.

Datasets can pin a certificate plan by declaring its path and SHA-256 in
`artifacts.certificate_plan`. The coherence runner then verifies its
published fields without additional flags. The analogous standalone keys are
`legacy_certificate_plan`, `whole_certificate_plan`, `sealed_certificate_plan`
and `pilot_certificate_plan`. A configured plan must include every required
result for that runner. An explicit plan on the coherence runner overrides
the configured plan and can cover selected paths.

Each entry is keyed by a relative path within the numerical output directory
and contains `spec`, `request`, `request_sha256` and optionally either
`optimum` or `block_nodes`. Input paths resolve relative to the plan. For
the dataset-configured coherence runner, successful ZIPs and
`CERTIFICATION.json` go to a new sibling directory named
`<output>.certificates`. An explicit plan must name a new directory outside the
numerical outputs. A failed field check blocks a successful run and can leave
the numerical output and its diagnostics on disk. The raw solver APIs and
external CLI produce numerical candidates that can be checked separately.

## Installed verifier

Distributions built from [PR #37](https://github.com/LimeGS/winding-field/pull/37)
or a later revision containing it include the Lean project and Python checker.
The published [`v2.0.0b1` release](https://github.com/LimeGS/winding-field/releases/tag/v2.0.0b1)
predates this feature. From a checkout that includes it, build both formats
with `python -m build` (the `dev` extra provides `build`). In a fresh Python
3.11 through 3.14 environment, install the resulting `.whl` or `.tar.gz` by path.

To install directly from the GitHub merge commit in that environment, run:

```sh
python -m pip install "git+https://github.com/LimeGS/winding-field.git@d4185a1ed18fa47242e1d2af0a11dd45909983e2"
```

Make Elan's `lake` available on PATH. It may download Lean 4.19.0 on first
use. Run this from a directory outside the checkout with your spec, field
and request files:

```sh
python -m field_certification problem.json field.npy --request request.json
```

Exit 0 means the requested property passed. Read `certified` and the digests
in the JSON receipt. To publish a ZIP add `--request-sha256` with the digest
from the independently trusted request and `--publish result.zip`.

Each installed invocation builds the shipped Lean sources in a writable
temporary directory. A runner with a certificate plan shares one build across
the fields in the plan. An editable checkout can reuse the local Lake build.
Elan and Lean are needed when verifying fields or running the proofs.
