# Coverage of output certificates

This inventory describes the properties exposed by the independent certificate
checker. A successful certificate binds the original request and decoded result.
The checker consumes a declared numerical model. External measurements and
the conversion from files to that model belong to the trust boundary described
in [README.md](README.md).

| Public output | Verified in Lean and exercised on a saved result | Outstanding production coverage |
|---|---|---|
| Quadratic B1, B2 and B3 | Exact optimum or nodewise error, explicit anchors, complete declared consensus groups. Exact residual enclosure where a strictly positive row margin is supplied. | General CT and prediction loading, production AFV arclength selection and calibration. Exact rectangular CT resampling and declared raw AFV knots are supported. |
| B3-R and B4 | Energy-gap certificate checks joint optimality of weighted Huber with shared free centers and the squared lower hinge. | Production witness generation and nodewise robust error bounds. |
| B5 | Bound on error for declared admissible rays admitting a finite minimizing witness. The same check identifies unreachable nodes. Public arrival runner can require the certificate. | Independent reconstruction of the full ray set from production geometry and certification of cyclic optima without a finite ranked witness. |
| Standalone legacy | Signed index equations and lower-median gauge checked on its persisted values. | Full dataset validation. The legacy publisher checks its outputs when the dataset pins its certificate plan. |
| Monolithic and tiled pilot | Shared independent specification checks produced NPY values after saving and assembly. The same tool accepts a published CLI merge directory after checking its pinned checkpoint and geometry. | The external CLI does not invoke the checker by default. |
| Persisted Schwarz | Checkpoint manifest and each chunk read under a writer lease, canonical numeric snapshot decoded by chunk on disk, and the full field checked on small inputs. Independent exact affine objectives can use a disk-indexed row stream and separate owner proofs. | Bounded-resource proofs for consensus, approximate-error and nonlinear objectives. Full-size reference datasets and GPU-host measurements. |

A published package contains the exact numerical payload, request, proof and
receipt. The coherence runner and standalone publishers automatically check their outputs when the dataset pins the corresponding plan.
Existing runner `converged` flags describe their original solver criteria.
