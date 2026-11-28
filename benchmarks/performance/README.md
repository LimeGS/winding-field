# CPU throughput harness

This opt-in harness measures CPU runtime on synthetic fixtures.
The [offline evaluator demo](../../examples/benchmark_demo.py)
exercises field scoring on a known synthetic ramp.
Each run snapshots source and harness, starts one child per scenario and creates
fresh checkpoint/mesh directories for every repetition. Existing output roots
are rejected. Run baseline and candidate with the same Python environment.
On macOS the harness records the CPU model by running
`sysctl -n machdep.cpu.brand_string`. A sandbox that denies this query
prevents the worker from writing its result.

```sh
# Use the active core Python environment for both versions.
PY=python
E=$(mktemp -d)
mkdir "$E/baseline"
git archive 8cfb1cb86ea95a220e97a6e8b7849899e361f12a src | tar -x -C "$E/baseline"
"$PY" benchmarks/performance/run.py --source "$E/baseline" \
  --commit 8cfb1cb86ea95a220e97a6e8b7849899e361f12a --output "$E/before"
"$PY" benchmarks/performance/run.py --source . --output "$E/after"
"$PY" benchmarks/performance/run.py --source "$E/baseline" \
  --commit 8cfb1cb86ea95a220e97a6e8b7849899e361f12a --output "$E/original-blocks" \
  --cases blocks-constraints --seed 423
"$PY" benchmarks/performance/run.py --source . --output "$E/cache-off" \
  --cases blocks-constraints --seed 423
"$PY" benchmarks/performance/run.py --source . --output "$E/cache-on" \
  --cases blocks-constraints --seed 423 --prepared-cache-bytes 10000000
```

`--cases` selects scenarios; `--repetitions` defaults to five warm measurements
after a first-call (cold) sample and another warm-up. Cold does not mean flushed
filesystem caches. Inputs, source/config hashes, actual parameters, dependency
versions, hardware, thread settings and raw timings are retained in JSON. Timing
includes small digest/output-validation costs, but not input construction/imports.
Each run saves exact source and harness scripts for replay.

The field-only core defaults to numerical cases. The retained `mesh`,
`mesh-offrange` and `mesh-large` cases reproduce historical surface-enabled core
snapshots only (install scikit-image for those snapshots and select them explicitly).
Current mesh extraction and its multi-level tile-preparation optimization live
in winding-field-cli; they are no longer core modules or core test dependencies.

The memory pass and instrumented pass are separate from timing samples. RSS is
process lifetime high-water; tracemalloc excludes untracked native allocations;
neither is retained-cache memory. Stage wrappers are inclusive and **non-additive**.
PCG's iterative envelope runs from the first RHS norm through the final true
residual norm. CPU conversion is not a CUDA transfer. Baseline inline mesh
preparation is line-traced and excludes mask creation; candidate preparation
includes it, so compare preparation counts rather than treating these durations
as identical regions. Eight-iteration arrival cases deliberately measure the
same fixed work budget; their unconverged receipts are retained, not promoted.

The harness disables CUDA for children and does not measure concurrent prefetch.
Do not sum overlapping stages or extrapolate these cases to full-scroll results.
See [the implementation report](../../docs/dev/PERFORMANCE_V2.md) for measured results,
counterexamples, cache limits and unchanged numerical/artifact contracts.
# Solver v3 balanced benchmark

For consensus indices, spectral PCG, templates/gathers and durable I/O, use
`v3.py` and [the v3 guide](../../docs/dev/PERFORMANCE_V3.md). It freezes both sources
and the executed harness, balances variants, excludes validation/hashing from
timed regions, and records separate diagnostics. The v2 results use
the original harness and must not be pooled with these samples.

## CUDA PCG timing

[`pcg_bench.py`](pcg_bench.py) measures eager and fused PCG on a synthetic
tile on one CUDA device with Triton available. The JSON contains separate
kernel timings, measured solve times, actual iteration counts and peak
allocated GPU memory. The byte counts used for effective bandwidth are
estimates from the implementation. For an end-to-end disk-backed field with
checkpoint I/O, use the
[Schwarz throughput driver](../winding/README.md#schwarz-numerical-and-physical-measurements).
