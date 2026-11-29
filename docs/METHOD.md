# Method

We approach winding counting as the recovery of a continuous layer coordinate,
`W(x)`, over the scroll volume. Within a locally consistent region, this
coordinate should vary little when moving along a papyrus layer and increase by
approximately one when crossing to the next. Surfaces of constant `W` are then
candidates for following the paper, while differences in `W` estimate how many
layer spacings separate two locations. The absolute zero is a reference choice;
the useful information lies in relative ordering and calibrated spacing, rather
than in assigning an integer label to every voxel at the outset.

Surface-orientation predictions suggest the direction across layers, and a
layer-density estimate supplies the expected rate of change in that direction.
Traced fibres provide complementary evidence: samples believed to lie on the
same local layer should have similar coordinate values. These observations are
noisy and need not form a mutually consistent gradient field, so integrating
them independently along different paths can accumulate drift. Our approach
instead estimates a field jointly, balancing agreement with the local gradient
observations against variation along fibres. A shared coarse reference carries
a common origin and scale into finer regions, helping their local refinements
remain mutually consistent.

The open problem is making that coherence preserve the physical winding count.
A constant field has no within-layer drift, and a compressed field can improve
that metric while losing separation between neighbouring layers. Reliable
counting therefore also requires justified orientation and calibration,
validation of between-layer separation, and explicit treatment of missing
evidence. Folds, breaks and the topology of a rolled sheet can require cuts or
linked local coordinate patches rather than one globally smooth numbering.
We assess candidates through coverage, intrafibre drift, separation controls
and matched CT overlays; smooth contours or numerical convergence alone do not
establish that the inferred layers are physically correct.

## Glossary

| Term | Meaning |
|---|---|
| Winding field `W(x)` | A continuous layer coordinate over the scroll volume: nearly constant along a papyrus sheet, about +1 per sheet crossed. |
| Sheet / layer | One wrap of the rolled papyrus. |
| AFV | A collection of traced fibre polylines used as within-sheet evidence. |
| Drift | Change of `W` along one fibre. Low drift measures within-fibre consistency. A constant field also has zero drift. |
| Separation | `W` difference across neighbouring sheets; it must stay near one per sheet. |
| Coarse reference / fine band | A low-resolution global field and the higher-resolution local refinements that inherit its origin and scale. |
| B1, B2 | Signed-gradient fit with fibre pairs. B1 rounds the endpoints to nodes. B2 interpolates them trilinearly and is the default global stage. |
| B3, B3-R, B4 | B3 fits fibre observations to shared centres. B3-R uses a Huber loss. B4 also uses squared lower-hinge penalties when transversal relations are available. The global runner supplies no such relations, so its B4 objective coincides with B3-R. The local runner can derive them from predicted geometry. |
| B5 | Unsigned anisotropic arrival from exterior seeds along discrete rays. Used by the arrival-boundary and local runners. |
| Frozen case | A saved, hash-bound evaluation input (fibre pairs, controls, frame) that candidates are scored against. |

## Algebraic accuracy in field units

`solve_field(..., field_atol=0.01)` requires both the usual residual tolerance
and a maximum algebraic error bound of 0.01 in the numerical field's units.
Dataset runners solve for the raw potential `phi` and convert
`solver.field_atol_turns` using `W = phi / sheet_step`. A weakly weighted gap can allow a
large change in field level while changing the relative equation residual very
little. The default `rtol` continues to measure the free equations, relative to
the reduced right-hand side or absolute when that right-hand side is zero.
The receipt records the residual norm and the scale used for this comparison.

Let $e$ be the error from the minimizer of the assembled quadratic objective,
$r=A_{FF}e$ on free nodes, and $E=e^T A_{FF}e$. A path to a hard anchor of
resistance $R$ gives $|e_i|^2\le R E$ by weighted Cauchy–Schwarz.
On a connected rectangular grid with every edge weight at least $w>0$, every node has a
path to the anchor with $R\le (n_x+n_y+n_z-3)/w$. A soft reference of weight
$u$ adds $1/u$ to the path. With $N_F$ free nodes,
$E=e^T r\le \sqrt{N_F}\,\|e\|_\infty\|r\|_2$, hence
$\|e\|_\infty\le R\sqrt{N_F}\|r\|_2$. A positive reference floor at every
node gives the additional bound $\|r\|_2/\min u$. Absolute constraint rows
can fix the level themselves. The built-in solver looks for a positive-weight
row with a resolvable nonzero coefficient sum, or two positive-weight rows
in the same consensus group with resolvably different sums. These witnesses
bound the constant mode together with the grid paths. If neither witness
resolves the level, it checks the stored binary coefficients for a nonzero
response before selecting a gauge. An unresolved absolute level raises an
error. When a shift leaves all positive-weight independent rows and centered
groups invariant, the solver can pin node zero and report `gauge.kind="zero"`.
The error bound then applies to that pinned problem.

The physical pair and consensus constructors express each trilinear sample's
eight binary64 weights in units of $2^{-53}$, assigning the rounding remainder
to its largest corner so the sum is exactly one. Each weight must stay within
$8\cdot2^{-53}$ of its original binary64 value and every positive corner must
survive. A pair with distinct endpoints must retain a nonzero difference.
For caller-supplied sparse rows, repeated coefficients at the same node must
sum to an exactly representable binary64 value. These rules let a saved row
inventory retain the same constant mode when reloaded. The host-side row
reductions require gradual underflow. A custom Schwarz provider that declares
shift invariance is responsible for that declaration. In FP32, an asserted
absolute level must also have a representable witness in the global rows.

The optional check first measures the free residual from the delivered field
in float64 (`field_residual_norm`). It then independently encloses that
residual on the CPU with outward-rounded binary64 grid operations and error
bounds for sparse reductions and norms. `field_residual_upper` is the upper
endpoint and `field_error_bound` converts it to field units. These bounds
concern the original observation, spacing, weight, reference and hard-value
arrays supplied by the caller and the declared quadratic rows, before conversion
to the iteration dtype. They assume IEEE binary64 operations and gradual
underflow. Inputs that cannot be read exactly in binary64, including integers
such as $2^{53}+1$, are rejected in this mode. A nonfinite or unavailable
enclosure cannot pass the requested accuracy check. The receipt records
`max_anchor_error` and rejects any mismatch of a declared hard value with
`reason="anchor_precision"`, even if the mismatch fits within the budget.

A returned field can have `reason="field_accuracy"` even when the reduced
residual is zero. For example, an increment may be smaller than one unit in
the last place at a large absolute field value, or arithmetic uncertainty can
be wider than the requested budget. A conservative geometric bound may also
require extra iterations. Observation, calibration and model errors need
separate checks against physical evidence.

## Certificates on persisted outputs

The optional solver error bound above concerns the solver's declared inputs and
its delivered field. A versioned Lean verification request pins a separate
mathematical specification by hash and checks the saved values. Depending on
the objective and request, it can establish exact optimality, a bound on
excess energy, or an error bound relative to the declared solution. Exact
arithmetic represents the values actually decoded from storage, including
their rounding. The [certificate coverage table](../lean-verification/COVERAGE.md)
lists the supported cases and premises.

CT registration, prediction quality, fibre selection and calibration can change
the objective itself. The [frozen-case evaluator](../benchmarks/winding/README.md)
measures drift and separation on declared pairs. The
[Schwarz and tiles comparison](../benchmarks/winding/README.md#schwarz-numerical-and-physical-measurements)
accepts independent annotated sheet samples for a physical distance check.
