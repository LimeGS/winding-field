# Contributing

This is research code: correctness and auditability matter more than feature
count. Keep scientific run records in the external research/data workspace.

## Development setup

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[test,dev]"
ruff format --check . && ruff check . && mypy
python -m pytest -q --cov=src --cov-report=term-missing
```

The Audit workflow runs the Python suite on 3.11 through 3.14 with CPU PyTorch.
Keep synthetic tests runnable on a CPU and independent of live services.
Some kernel tests also exercise CUDA when it is available. The `test` extra
includes Zarr. Use the `data` extra for a runtime installation with Zarr and
numcodecs. Surface and plotting tools live in
[winding-field-cli](https://github.com/LimeGS/winding-field-cli).

Record user-visible changes under Unreleased in [CHANGELOG.md](CHANGELOG.md).
Fetch the target branch and run `python tools/verify.py` before opening a
pull request. Inspect the individual steps in `.verify/VERIFY.json`. The
summary can say `PASS` when a baseline comparison has status `WARN` and when
a difference appears in the candidate's `tools/verify-approved.json`.
[Review checklist](REVIEW.md)

For changes to mathematical contracts, the checker or its packaging, follow
the [Lean verification guide](lean-verification/README.md#run-from-the-repository-root).
The `proofs-and-bridges` check is required for merges into `main`.

## What a change should ship with

- **A test for non-trivial logic** (a branch, a loop, a parser, anything
  numeric with a boundary). Ordinary tests are deterministic and assert on
  behavior, not on incidental formatting.
- **Updated documentation alongside behavior changes** — API/CLI contracts,
  installation instructions and the benchmark guide belong with the code.
- **External run evidence**: preserve inputs, source identities and original
  output manifests in the data workspace. Record corrections there instead of
  rewriting an old run. Keep experiment logs, reports and snapshots out of the
  public checkout.
- **No real data**: no CT, labels, coordinates, AFV files, weights, or
  screenshots of scroll data in commits beyond the documented README
  illustrations. See [`DATA.md`](DATA.md).

## Style

One policy, enforced by `ruff` (see `pyproject.toml`):

```bash
ruff format .        # apply
ruff check .         # lint (E4/E7/E9/F/W/I/UP)
mypy                 # types; annotate new public interfaces and boundaries
```

Suppressions must be narrow and explained in a comment. Keep comments for
constraints and decisions the code cannot show, not for narrating the code.

The Audit test job enforces a 90% statement-coverage floor over `src/` in
aggregate. Use the
same command locally to find untested behavior:

```bash
python -m pytest --cov=src --cov-report=term-missing
```

Cover real outputs, invalid inputs, source identity and cleanup/failure behavior.
Do not lower the floor or omit modules to make a change pass. Numerical coverage
is not evidence of physical correctness, and this gate does not measure branches.

Mypy checks annotated functions and `tests/test_solver_interface.py`; it does
not check every research-function body. Keep array shape/range validation at
runtime, and add typed caller cases when changing the supported interface.

## Packaging and compatibility

```bash
python -m build
```

The default build creates an sdist and builds a wheel from it. CI exercises the
synthetic example with `python -I` after installing each artifact, preventing
checkout imports from masking missing files. Run that example when verifying
a local installation too.

The Lean job installs the wheel and the sdist into separate virtual environments
that share the runner's preinstalled dependencies. From outside the checkout,
it checks that the verifier module resolves inside each environment, then tests
acceptance of a known minimizer and rejection of a perturbed saved field with
Elan on PATH. [Installed verifier test](tools/smoke_installed_certification.py)

Record the commit and distribution hash to identify an installed build. The
`v2.0.0b1` tag and the first post-tag revision shipping the Lean verifier have
the same package version. Scientific results also require the relevant evidence
hashes. Breaking API changes bump the major version, compatible features bump the minor version,
and fixes bump the patch version. Keep migration notes with the change. No
automated publication is configured.

## Submitting

- Keep commits focused; describe what changed and what it was supposed to
  honour (especially for anything touching measured results).
- Pull requests should state: what changed, how it was verified (the exact
  command), and any limitation or residual uncertainty.
- If a fix corrects a previously recorded result, describe the effect and
  preserve the old receipt alongside the correction in the external workspace.

## Releases

Use the tagged [GitHub releases](https://github.com/LimeGS/winding-field/releases)
for released source. Use the commit and artifact hashes for a development build.
Maintenance and release scheduling are best effort.
