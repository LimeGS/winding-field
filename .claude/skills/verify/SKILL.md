---
name: verify
description: Run the winding-field compatibility probes and examples against a baseline commit, inspect the step evidence, and review diff-triggered checklist items before pushing changes.
---

# Verify

From the repository root, with the dev environment installed (`pip install -e ".[test,dev]"`):

```bash
python tools/verify.py
```

The default baseline is `origin/main` (fetch it first). Use `--baseline <ref>`
for a specific commit, `--steps a,b` for a subset, and a **fresh** `--out DIR`
to retain work files. Read the receipt at `.verify/VERIFY.json`, or select a
path with `--receipt`. Any failed step yields exit status 1. Warnings alone
yield a successful exit, including when the baseline probe cannot run.

## Steps

| Step | Evidence | Typical failure |
|---|---|---|
| `review` | Lists REVIEW.md items triggered by the diff (from the baseline's REVIEW.md) | — informational: check each listed item |
| `api` | Compares captured callable names, parameter names and defaults in the listed flat modules, and runner option names and choices. Checks removals against the approval file. Parameter order and kinds are outside this probe. | Removed parameter or changed default |
| `golden` | Compares hashes on two solver problems, two block configurations and the synthetic B2 build, and the iteration count for the ramp. Checks changed keys against the approval file and requires parity between the two candidate block configurations. | Unexpected change to fixture outputs |
| `e2e` | Runs the three checkout examples with the candidate source on the import path, checks their exit codes and records each final stdout line. | Example exits unsuccessfully |
| `cross-version` | For one synthetic block case, compares resumed chunk hashes and completed-sweep history to an uninterrupted candidate run. On a refusal, checks that `CHECKPOINT.json` retained its bytes. | Changed manifest on refusal or unequal resumed results |

Review the requested baseline, step statuses and exemptions in the receipt.
CI normally runs the baseline's verifier and checklist against the candidate.
The candidate supplies the approval file as well as the implementation,
examples and fixtures. Installed-package and Lean checks run in separate CI jobs.

## When a step fails

1. Read the evidence in `.verify/VERIFY.json`.
2. Fix the code, not the check. If the difference is intended, add it to
   `tools/verify-approved.json` with a reason and say so in the PR body (REVIEW.md R9).
3. Three rounds on the same failure without progress: stop and ask the user, with the
   evidence.

## Before committing

- `ruff format` and `ruff check` on touched files, `mypy`, the related tests, then
  `python tools/verify.py`.
- Stamp the commit message: `Verified: tools/verify.py PASS (baseline <sha7>)` or
  `Verified: none (<reason>)`.
- A public API change reaches the CLI only through its pinned core revision: run the CLI's
  verifier with this core installed before proposing the pin bump (REVIEW.md R5).
