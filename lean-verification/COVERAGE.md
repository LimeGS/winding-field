# Coverage of output certificates

This inventory describes the properties exposed by the independent certificate
checker. A successful versioned check records the hashes of the request,
specification and saved field. Publication additionally requires the expected
request hash from an independent source.
The checker consumes a declared numerical model. External measurements and
the conversion from files to that model belong to the trust boundary described
in [README.md](README.md).

| Output or objective | Property available on the declared model | Outstanding production coverage |
|---|---|---|
| Quadratic B1, B2 and B3 | Exact stationarity implies a global minimum over feasible rational fields. A `max_error_turns` or `residual_max_error_turns` request bounds distance to a certified minimizer; a `resistance_max_error_turns` request proves uniqueness and bounds L∞ error to the exact stationary field via a `sqrt`-free spanning forest without an external `y*` witness (supported monotonically or partitioned via `--block-nodes`). | General CT and prediction loading, production AFV arclength selection and calibration. The checker supports rectangular nearest-neighbour CT resampling and declared raw AFV knots. |
| B3-R and B4 | Lean checks joint optimality of an independently supplied reference and bounds the candidate's excess objective for weighted square, Huber and squared lower-hinge rows. Huber and square observations may share free centers. | Production witness generation and nodewise robust error bounds. |
| B5 | Bound on error for declared admissible rays admitting a finite minimizing witness. The same check identifies unreachable nodes. Public arrival runner can require the certificate. | Independent reconstruction of the full ray set from production geometry and certification of cyclic optima without a finite ranked witness. |
| Standalone legacy | The reference minimizes the declared signed index-grid objective. Lean checks the lower-median-zero gauge for both fields and the saved candidate's nodewise distance to the reference. | Full dataset validation. The legacy publisher checks its outputs when the dataset pins its certificate plan. |
| Monolithic and tiled pilot | An independently supplied specification checks produced NPY values after saving and assembly. The same tool accepts a complete published CLI merge directory after checking its pinned checkpoint and geometry. | The external CLI requires a separate certification invocation. |
| Persisted Schwarz | Python checks the manifest and chunks under a writer lease and stages the decoded numerical field one chunk at a time. For exact independent quadratic rows, Lean checks global optimality (`exact_minimum`) or resistance spanning-forest L∞ error enclosure (`resistance_max_error_turns`, including soft 1-node ground pins without hard anchors) across complete owner partitions on FP32/FP64 NPYs and `BlockStore` checkpoints. | Python translates the frozen field and original rows into a shared sparse Lean model (`RowTree`, `StepTree`, `FieldValues`). Consensus and `max_error_turns` / `residual_max_error_turns` checks still build whole-volume models. Storage coverage alone leaves observational support open. |

The [bridge fixtures](bridge/) exercise representative saved outputs for these
contracts. A certificate applies to the particular saved field and model named
in its receipt. Full dataset reconstruction and measurements on production
GPUs are separate from these fixtures.

A certificate ZIP contains the exact numerical payload, specification, request
and receipt. A monolithic check includes its proof. An owner-mode check includes
the shared model, owner inventory, per-owner proofs and global proof, plus
the pinned NDJSON rows when supplied. Other
evidence referenced by hash remains external. The coherence runner and supported standalone publishers
check their outputs when the dataset pins the corresponding plan. A runner's
`converged` status describes its solver criterion. Consult the independent
certificate receipt for the property proved about the saved field.
