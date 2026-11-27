# Numerical contracts in Lean

The core has two Lean 4.19 specifications with executable Python comparisons.

| Contract | What the kernel checks | Link to the implementation |
|---|---|---|
| Fibre pair selection | Binary search and rank lookup reproduce the dense row-major enumeration for the same ranks and a predicate monotone within each row. | [Proof and source correspondence](FIBRE_SELECTOR.md) |
| Two-level Schwarz | For weighted grid edges and interpolated fibre-pair rows, assembly over owned fine nodes gives exactly the global Galerkin matrix, entry by entry. The raw matrix is symmetric. | [Theorems](WindingPilot/Galerkin.lean) · [Core integration tests](bridge/test_galerkin_bridge.py) |

## Schwarz operator

Let `C[r,i]` be the signed coefficient on fine node `i` for row `r`, and `w[r]` its weight. For a grid edge the coefficients are +1 and −1, and the weight is the mean of the two node weights. A fibre pair contributes the difference of its two interpolation stencils. Let `P` be the prolongator from coarse to fine nodes. Define `Q[i,a]` as `P[i,a]` for a free node and zero for a prescribed node. The values prescribed by the anchors belong to the right-hand side. Their mask determines which rows of `P` contribute to the matrix.

* `globalEntry` constructs the fine entries from all rows and evaluates the dense product `Qᵀ (Cᵀ diag(w) C) Q`.
* `assembledEntry` takes one block at a time. The left projected stencil uses only its owned nodes. The right projected stencil is the sum over its crop and the rest of the fine grid. An exterior **free** node retains its coefficient. An exterior **fixed** node contributes zero.
* `assembled_eq_global` proves these two independently defined calculations agree when concatenating the blocks’ owned lists gives a permutation of the fine nodes. The executable uses `0, …, n−1`, checks exactly one owner per node, and checks that every crop contains its owned nodes. Crops may overlap.
* `assembled_symmetric` proves symmetry before the solver filters weakly supported coarse nodes or explicitly symmetrizes the matrix.
* `global_scaled` proves the common-denominator scaling law. Multiplying all weights by `s_w`, all row coefficients by `s_c` and all prolongation coefficients by `s_p` multiplies each entry by `s_w (s_c s_p)²`. This lets the bridge compare exact integer numerators for small rational problems.

The formal domain is unbounded integers with the common-denominator interpretation above. The correspondence with Python is tested on raw `COARSE_OPERATOR.npz` checkpoints from [solve_blocks](../../src/block_solver.py). The fixtures specify the fine edges, fibre coefficients, anchor mask, crops and interpolation independently of the core. They exercise a fixed exterior endpoint, a free exterior endpoint, two ownership partitions, a short final coarse interval, and an interior fine node that interpolates all eight coarse corners. The chosen binary fractions permit exact comparisons with the FP64 output. Group-mean elimination, right-hand sides, energy steps, convergence, general floating-point error and CUDA execution have separate correctness requirements.

## Run from the repository root

Install the core test dependencies for this checkout (Python 3.11 or 3.12) and make `lake` available through Elan. The toolchain version is pinned in [lean-toolchain](lean-toolchain). The proof project uses Lean's standard library.

```sh
python -m pip install -e '.[test]'
(cd formal/lean && lake --wfail build)
python formal/lean/scripts/check_axioms.py
python -m pytest -q formal/lean/bridge tests/test_fibre_selection.py
```

The audit checks the transitive dependencies of every declared theorem against the list of permitted Lean foundations. Each JSONL input line to `formal/lean/.lake/build/bin/galerkin_bridge` supplies `blocks` and `crops` (lists of fine-node ids), `free` (a Boolean mask), `weights`, `rows` (one coefficient vector per weight), and `prolongation` (one vector per fine node). Its output contains the integer matrices `global` and `assembled`.

For example, fine node 1 is fixed in the following two-node grid. Both calculations give `[[3]]`.

```json
{"blocks":[[0],[1]],"crops":[[0],[1]],"free":[true,false],"weights":[3],"rows":[[1,-1]],"prolongation":[[1],[1]]}
```
