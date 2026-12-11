---
name: final-check
description: Final verification of code modifications via pre-commit — whitespace, black, pycln, isort, mypy, pylint, pytest over every tracked and untracked file. ALWAYS the last step after modifying Python code, before declaring the work done or committing (« vérifie », « final check », « lance le check », « assure-toi que tout passe »).
---

# Final check

`.pre-commit-config.yaml` (`fail_fast: true`), in order, stops at the first failure: whitespace
hooks (end-of-file, trailing whitespace, line endings, TOML/YAML syntax), black, pycln, isort,
then mypy and pylint on `src/liquid_networks tests`, then `pytest tests`.

## 0. Self-review first

The pipeline checks that the code type-checks and passes; it does not check that it is right.
Before running it, re-read the diff against `CLAUDE.md`:

- no shared surface changed without a validated question (`design-gate` §5 checklist: getters,
  properties, threaded parameters, usage leaks, flags/defaults);
- no comment longer than one line, none that paraphrases or justifies, no docstring;
- nothing unrequested: no extra option, default, feature, refactor;
- a formulation change states its relation to `docs/ltc_formulation.md`.

## 1. Run

From the repo root (`.venv` absent or out of sync ⟹ skill `setup-venv` first):

```shell
uv run pre-commit run --files $(git ls-files -co --exclude-standard)
```

Untracked files are checked too (ignored ones are not): no staging needed. `--all-files` would
skip untracked files. First run on a machine installs the hook environments (network).

## 2. Read failures

- **Whitespace / black / pycln / isort**: fix files in place and report « Failed » once; their
  fixes are part of the change. Re-run: it must pass without further modification.
- **mypy / pylint / pytest**: a real failure. Read the error, fix the cause (never a
  `# type: ignore` or `# pylint: disable` added to get green without the developer's OK), re-run
  from step 1.
- A failure in code the change did not touch is pre-existing: say so with its output, never hide
  it, never fix it unasked.

## 3. Done criterion

One full run where every hook reports `Passed` (or `Skipped`) and the command exits 0. Otherwise
the work is not done: quote the failing hook's output and say what remains.
