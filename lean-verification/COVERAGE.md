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
| Quadratic B1, B2 and B3 | Exact stationarity implies a global minimum over feasible rational fields. An error request can instead check distance to a certified minimizer. A residual enclosure requires a certified stationary reference and positive scaled row margins large enough for the measured residual. | General CT and prediction loading, production AFV arclength selection and calibration. The checker supports rectangular nearest-neighbour CT resampling and declared raw AFV knots. |
| B3-R and B4 | Lean checks joint optimality of an independently supplied reference and bounds the candidate's excess objective for weighted square, Huber and squared lower-hinge rows. Huber and square observations may share free centers. | Production witness generation and nodewise robust error bounds. |
| B5 | Bound on error for declared admissible rays admitting a finite minimizing witness. The same check identifies unreachable nodes. Public arrival runner can require the certificate. | Independent reconstruction of the full ray set from production geometry and certification of cyclic optima without a finite ranked witness. |
| Standalone legacy | The reference minimizes the declared signed index-grid objective. Lean checks the lower-median-zero gauge for both fields and the saved candidate's nodewise distance to the reference. | Full dataset validation. The legacy publisher checks its outputs when the dataset pins its certificate plan. |
| Monolithic and tiled pilot | An independently supplied specification checks produced NPY values after saving and assembly. The same tool accepts a complete published CLI merge directory after checking its pinned checkpoint and geometry. | The external CLI requires a separate certification invocation. |
| Persisted Schwarz | Python checks the manifest and chunks under a writer lease and stages the decoded numerical field one chunk at a time. For exact independent quadratic rows, Lean checks the global rows at each owned coordinate, complete owner coverage, and global optimality for the staged values. | Python translates the frozen field and original rows into a shared sparse Lean model. This model scales with the whole field and all nonzero terms. Consensus and approximate-error checks still build whole-volume models. Storage coverage alone leaves observational support open. |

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
