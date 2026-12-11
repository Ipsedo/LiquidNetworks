---
name: analyze-run
description: Analyse one LiquidNetworks training run logged in MLflow (metrics loss, loss_smoothed, grad_norm, valid_loss; params; checkpoints in its output_folder) against the exact code of the run (effective commit, diff vs the previous run), then write <kdir>/analysis.md. Use whenever a run or its metrics must be read (« analyse le run X », « où en est le run », « regarde les métriques de X », « qu'est-ce qui s'est passé dans ce run »), and for any question answered from a run's MLflow metrics (« la valid_loss remonte », « ça diverge quand ? », « regarde à la fin », a turn, a break, a trend).
---

# Run analysis

Input: an MLflow run name (the `run_name` of `train`) or run id. The scripts reach the server
through `MLFLOW_TRACKING_URI` (environment); unset or unreachable ⟹ ask the developer, never
guess a URI.
Output: `<kdir>/analysis.md` (`<kdir>` = the run folder of the knowledge base, CLAUDE.md) and a
short chat summary.

**Training-loop metrics only** (`docs/ml_method.md` M7): nothing read here supports « bon /
meilleur »; a verdict on the run needs its task metrics from `predict` on held-out data.

Role: establish facts, expose options. Deciding is the developer's (`CLAUDE.md` gates). Reading
discipline, noise floor and vocabulary: `docs/ml_method.md`.

## 0. Identity

`uv run python .claude/skills/analyze-run/scripts/run_identity.py <run>` prints `<kdir>`,
creating it with `run.md` if absent (on another machine than the launch one: `--host <name>`,
diff at launch then unknown). While the run is `RUNNING` on this machine, this captures the
uncommitted diff (`launch.patch`): do it first.

## 1. Numeric summary

From the repo root:

```shell
uv run python .claude/skills/analyze-run/scripts/analyze_run.py <run> [--prev <reference_run>] [--json]
```

≈ 3 s. Prints: identity, status, launch → last metric, last step, throughput in steps/h, params,
commit at launch (MLflow tag `mlflow.source.git.commit` when present, else git at the launch
date), commits ≤ 90 min after launch, per metric: count, non-finite values, first/last/min/max
with their step, 10 step slices (mean ± sd), automatic signals (non-finite values, `grad_norm`
spikes, overfitting lead); with `--prev`: params diff and code diff **excluding comments and
whitespace** between effective commits. Signals are leads, not verdicts.

## 2. Establish the exact code of the run

1. **Effective commit.** The developer may launch before committing: commits ≤ 90 min after
   launch are flagged as "may contain the run's code". Confirm it:
   - the run's params must equal the CLI defaults of `src/liquid_networks/__main__.py` at the
     effective commit (`git show <hash>:<path>`), except the options passed explicitly;
   - read `<kdir>/run.md` (identity table: commit at launch, uncommitted diff, `launch.patch`)
     and the neighbouring runs' (listed in `.claude/knowledge/INDEX.md`). Note and git
     disagreeing is a finding: state it.
2. **Read the code at the effective commit, never the working tree** (`git show <hash>:<path>`)
   for everything the params do not hold:
   - cell and solver: `networks/liquid_cell.py`; unrolling and initial state:
     `networks/abstract_recurent.py`;
   - the task head of the run's `task_type`: `networks/__init__.py` registry →
     `networks/recurrents/*.py`; its loss: `networks/losses.py`;
   - dataset and preprocessing: `data/datasets/<dataset>.py`, `data/transform.py`;
   - training loop, metric definitions, eval cadence: `train.py`, `metrics.py`, `predict.py`.
3. **What differs from the previous run**: read the real diff of the files the script lists
   (`git diff <from> <to> -- <file>`), not commit messages. Name the change(s) under test.
   Several ⟹ **confounded**: say it, attribute nothing.

## 3. Read the metrics

`step` = optimiser steps (`tqdm_bar.n`); one epoch = ⌊len(train) / batch_size⌋ steps
(`drop_last`). Checkpoint `ltc_N.pt` ⟹ step N (saved every `--save-every` steps, after the step's
update). Metrics change between commits: trust the logged keys and, for an unknown or suspicious
one, its definition at the effective commit.

| metric | meaning (as of 2026-12-11 — re-verify at the run's commit) |
|---|---|
| `loss` | training loss of the last batch, reduction `batchmean` of the task's loss |
| `loss_smoothed` | mean of the last `--metric-window-size` batch losses (window starts with a 0.0 seed) ⟹ lags |
| `grad_norm` | mean over parameters of the per-parameter gradient norm, **after** `clip_grad_norm_(…, 1.0)` |
| `valid_loss` | mean loss per example over the whole validation set, every `--eval-every` steps (model in eval mode) |
| `eval_loss` | `predict` runs only: mean loss per example on the evaluated dataset |

## 4. Interpret

- Read `.claude/knowledge/INDEX.md` and the linked notes (lineage runs). **Never** re-propose a
  lever recorded as refused, nor a cause recorded as ruled out.
- Compare at **equal step** and equal batch size; different batch sizes ⟹ compare at equal
  examples seen (step × batch_size) or wall-clock. One isolated record proves nothing; the seed
  noise floor is unknown until two runs differ by the seed only.
- Regimes to recognise: divergence (non-finite loss; solver denominator, see
  `docs/ltc_formulation.md`), clipping regime (`grad_norm` flat at the clip level),
  overfitting (`valid_loss` minimum then rise while `loss_smoothed` falls), underfitting
  (`loss` at the trivial floor), plateau.
- **Cross-reading, every time the metrics are read** (analysis or ad hoc question). **Break** = a
  change of level or slope of any metric beyond its window sd. Never read a subset of metrics:
  1. Overview: the 10 slices of every metric from step 1; list every break with its
     approximate step, per metric.
  2. Each break: `uv run python .claude/skills/analyze-run/scripts/cross_windows.py <run> --at
     <step> [--half-width <steps>]` (every metric, mean ± sd before / after, shift in sd); state
     which metrics co-move, which lead, which stay flat. A co-movement is a lead, never a cause
     (`ml-hypothesis`).
- The training metrics say nothing about task quality (accuracy, F1, per-class errors). If the
  question needs it, **ask to run the evaluation** (`predict` on the named checkpoints, launch
  gated by `CLAUDE.md` G7) instead of concluding or merely suggesting.
- Every quantitative statement carries its run and step.
- Any cause or remedy that comes out of the analysis follows `ml-hypothesis` (fast evaluator
  attached, gates applied).

## 5. Write `<kdir>/analysis.md`

English (Claude's wording), no filler, LaTeX for any formula:

1. **Header**: run name and id, task type, dataset, launch → last metric, running/finished,
   last step, throughput, effective commit (with confidence).
2. **What this run tests**: params + code diff vs the previous run, hypothesis (run notes),
   confounded changes, any typed imposition by the developer.
3. **Metrics reading**: trajectory by phase, breaks, key numbers at equal step against the
   reference runs known in the run notes.
4. **Diagnosis**: mechanisms with their evidence; separate established / within noise /
   undecided.
5. **Options** (no decision), each with its fast evaluator, and **markers**: what to watch, at
   which step, which checkpoint to evaluate.

Then a short chat summary linking the file. A newly established fact updates the `<kdir>/run.md`
(« Established facts ») and the run's line in `.claude/knowledge/INDEX.md` (create it if absent:
`- [<run_name>](runs/<kdir name>/run.md) — <one-line state>`).

## Script tests

`uv run pytest -q .claude/skills` (≈ 25 s, temporary sqlite store). Run after editing a script.
