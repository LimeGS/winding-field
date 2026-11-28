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
| Drift | Change of `W` along one fibre; low drift means the field follows the sheet. |
| Separation | `W` difference across neighbouring sheets; it must stay near one per sheet. |
| Coarse reference / fine band | A low-resolution global field and the higher-resolution local refinements that inherit its origin and scale. |
| B1, B2, B3, B3-R, B4 | Implemented global construction variants of `tools/run_coherence.py`; B2 is the default. |
| Frozen case | A saved, hash-bound evaluation input (fibre pairs, controls, frame) that candidates are scored against. |

## Algebraic accuracy in field units

`solve_field(..., field_atol=0.01)` requires both the usual residual tolerance
and a maximum algebraic error bound of 0.01 in the units of the field. For a
winding coordinate those units are turns. A weakly weighted gap can allow a
large change in field level while changing the relative equation residual very
little. The default `rtol` continues to measure the free equations, relative to
the reduced right-hand side or absolute when that right-hand side is zero.
The receipt records the residual norm and the scale used for this comparison.

Let $e$ be the error from the minimizer of the assembled quadratic objective,
$r=A_{FF}e$ on free nodes, and $E=e^T A_{FF}e$. A path to a hard anchor of
resistance $R$ gives $|e_i|^2\le R E$ by weighted Cauchy–Schwarz.
On a rectangular grid with minimum positive edge weight $w$, every node has a
path to the anchor with $R\le (n_x+n_y+n_z-3)/w$. A soft reference of weight
$u$ adds $1/u$ to the path. With $N_F$ free nodes,
$E=e^T r\le \sqrt{N_F}\,\|e\|_\infty\|r\|_2$, hence
$\|e\|_\infty\le R\sqrt{N_F}\|r\|_2$. A positive reference floor at every
node gives the additional bound $\|r\|_2/\min u$. Absolute constraint rows
can fix the level themselves. In that case the solver uses a row with nonzero
coefficient sum, or a pair of grouped rows with different sums, together with
the same grid paths. Difference rows and equal-sum consensus rows preserve
the constant mode and the solver supplies its usual zero gauge.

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
its delivered field. For an independent check, the Lean verifier checks saved
values against a separate, hash-bound mathematical specification. Depending on
the objective and request, it can establish exact optimality, a bound on
excess energy, or an error bound relative to the declared solution. Exact
arithmetic represents the values actually decoded from storage, including
their rounding. The [certificate coverage table](../lean-verification/COVERAGE.md)
lists the supported cases and premises.

CT registration, prediction quality, fibre selection and calibration can change
the objective itself. Use independent traces or annotated surfaces with the
[frozen-case evaluator](../benchmarks/winding/README.md) to assess physical
correspondence.
