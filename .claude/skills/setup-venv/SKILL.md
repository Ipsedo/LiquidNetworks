---
name: setup-venv
description: Create or sync the uv virtualenv (.venv) at the repo root used by the code, the tests, pre-commit and the analysis scripts of the skills. Run when `.venv` is absent, when `uv.lock` / `pyproject.toml` changed, or when an import fails on a declared dependency.
---

# Setup venv

Idempotent. From the repo root:

```shell
uv sync
uv run python --version
```

- `uv sync` installs the project and the `dev` group (mypy, pylint, pytest, pre-commit) from
  `uv.lock`; the `notebooks` group (jupyter, torchaudio: used by `notebooks/` only, not by `src/`)
  is added by `uv sync --group notebooks`; never `pip install` into `.venv`, never edit `uv.lock` by hand.
- Call everything through `uv run …`; never `source` the activate script (non-interactive shell).
- Interpreter: `.python-version` (3.14). `uv` recreates `.venv` when it was built by another
  interpreter: expected, not an error.
- Adding or removing a dependency is a G2 question (`uv add` / `uv remove` only after the
  developer's answer).
- Report: venv created / synced, Python version.
