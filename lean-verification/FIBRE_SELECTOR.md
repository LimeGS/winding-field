# Fibre pair selection

The selector model originates in commit `5356bbd` and was developed against
`coherence_pipeline._sample_arclength_pairs` at `82e0496`. The executable bridge
compares it with the selector imported from the checkout under test.

## Contract

Given `m` samples, enumerate all eligible pairs `(i,j)` with `0 ≤ i < j < m`
in row-major order. The eligibility predicate must be monotone within each row.
That is, if `(i,j)` is eligible, then all later column indices in the same row
are eligible. The first eligible column can increase or decrease between rows.

The optimized model performs a binary search per row to locate the eligible
suffix, accumulates suffix lengths and finds each requested rank by a second
binary search. Empty rows can give consecutive equal prefix sums. The second
search selects the first prefix end strictly greater than the requested rank.

```lean
theorem select_exact (hmono : RowMonotone m e) (R : List Nat) :
    select m e R = R.map (fun r => (referencePairs m e)[r]?)
```

The reference constructs the dense filtered triangle independently. The theorem
covers repetitions, arbitrary rank order and invalid ranks. Each invalid rank
retains its position with a missing result. With the sampling policy used in the
core, the model returns all pairs when the population is at most eight. For a
larger population, the caller supplies eight valid, distinct ranks in increasing
order. The selector returns the eight corresponding pairs. The Python caller
draws those ranks without replacement and sorts them.

## Checking the implementation

The [Python comparison](bridge/test_p1_bridge.py) builds an independent dense
oracle and compares it with production NumPy and the executable [Lean
model](Main.lean). Inputs include seed-controlled float64 arrays, boundary
cases, empty rows and row-monotone predicates whose starts vary in either
direction. The proof takes eligibility and ranks as inputs. The bridge exercises
float64 threshold arithmetic, vectorization and RNG correspondence empirically.

The binary search is in [Search.lean](WindingPilot/Search.lean), rank lookup
in [Unrank.lean](WindingPilot/Unrank.lean), and the selection and sampling
properties in [Properties.lean](WindingPilot/Properties.lean). The project
[verification commands](README.md#run-from-the-repository-root) build the
executable and audit the transitive axioms of the declarations.
