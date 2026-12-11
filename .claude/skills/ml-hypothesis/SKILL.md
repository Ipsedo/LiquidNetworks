---
name: ml-hypothesis
description: Mandatory method before proposing any cause or remedy for a learning problem of the LTC models — loss stuck or diverging, NaN, exploding or vanishing gradients, overfitting (valid_loss rising), underfitting, unstable ODE state, τ or A drifting, a task head not learning, results below the paper. Turns the idea into a refutable hypothesis with a fast evaluator (evaluation of existing checkpoints, offline reading of MLflow metrics, gradient/state probe on a checkpoint, synthetic unit test, ablation at inference), runs that evaluator once the developer authorised its launch (CLAUDE.md G7), and applies the gates for tactical trainings and confounded changes. Use for « pourquoi il n'apprend pas », « pourquoi ça overfit », « qu'est-ce qu'on essaie », « propose une solution », « quelle piste », « comment vérifier que X marche », « est-ce fidèle au papier », and before suggesting any change to the cell, the solver, a head, a loss, the preprocessing, the optimiser or a hyperparameter.
---

# ML hypothesis → evaluator → remedy

Method: read `docs/ml_method.md` in full first. It defines symptom / cause / remedy / evaluator /
fast evaluator / tactical training / confound / noise floor / trivial floor and the invariants
M1–M7. Formulation reference: `docs/ltc_formulation.md`. This skill is the operational sequence.

## 1. Pin the symptom

- Latest facts on the run: `analyze-run` (MLflow metrics), the run's `<kdir>/evals/*.md` if
  checkpoints were evaluated. Use their written outputs if up to date.
- State the symptom with numbers, run, step, the trivial floor (majority class / mean
  predictor) and the reference run at equal step. Rule out artefacts first (`loss_smoothed`
  window lag, `valid_loss` sampled only every `--eval-every` steps, `grad_norm` is the mean
  of per-parameter gradient norms *after* clipping to a total norm of 1, a loss whose reduction changed
  between commits, `drop_last` on small datasets).

## 2. Load prior knowledge

`docs/decisions.md` (refused / lifted levers) + `.claude/knowledge/INDEX.md` + the notes of the
run lineage + `docs/ltc_formulation.md` (deviations already known). Extract three lists and keep
them in view: **refused levers**, **causes ruled out**, **intended designs**. None of them is
re-proposed without new evidence, and the evidence is then stated first.
The developer says « on tourne en rond » ⟹ before any new proposal, name the circle: what was
removed and never restored, and which runs varied only what was left.

## 3. Candidate causes and the discriminating measurement

List candidates (bug, artefact, code/run mismatch, data leakage or split, normalisation,
solver stiffness — denominator $1 + \Delta t(1/\tau + f)$ near 0 —, $f < 0$ with a non-positive
activation, initial state noise, optimisation budget, learning rate, capacity, head or pooling,
loss reduction…). For each, the measurement whose outcome differs from its competitors'. Pick by
eliminations per unit of cost. Instruments: `docs/ml_method.md` §Procedure 4.

## 4. Run the fast evaluators — launch through G7

Free: writing new analysis or evaluation scripts, reading MLflow metrics and existing prediction
exports with a script under 1 min. Gated by `CLAUDE.md` G7 (`AskUserQuestion` first, with duration
and clock end time): `predict` on a checkpoint, a probe of states/gradients over a dataset, an
offline bench, any script over 1 min, a worktree at the run's effective commit when the model
code differs. Exhaust the free readings before asking.

Constraints:
- no shared surface touched (else `design-gate`), nothing a training reads;
- an evaluation shares the GPU with a running training — launch in background, state the cost;
- new measurement code lives with the skills' scripts (`.claude/skills/*/scripts/`) or in a
  scratchpad script importing `liquid_networks`, never inside model, dataset or training classes
  (usage leak);
- load a checkpoint with the code of its run (worktree at the effective commit) when the model
  code changed since;
- validate a new instrument on a case with a known answer (`ltc_0.pt` ≈ untrained reference, a
  synthetic input, an analytic solution of the ODE) before trusting it;
- report the verdict whatever it is: established / within noise / undecided, with counts.

## 5. Propose

Chat, French, conclusion first (shape in `docs/ml_method.md` §Output). Each proposal carries its
fast evaluator in full: metric, population, prediction if true, prediction if false, noise
floor, cost, and the result when already run. No evaluator ⟹ not a proposal; say what is
missing.

Form: the mechanism as LaTeX formulas (ODE, solver step, loss, gradient, expected value —
symbols defined once), the structure as a diagram (plug-in point, gradient flow and detach
points, causal chain). The same form applies to the technical detail that precedes a formulation
question. State the relation to the paper (`docs/ltc_formulation.md`): faithful, or a named
deviation.

Then the gates, each one explicit:

| situation | gate |
|---|---|
| remedy changes the formulation (cell, solver, $f$, $\tau$, $A$, initial state, encoder, head, pooling, loss, preprocessing, target) | technical detail first, then `AskUserQuestion`, **one question per piece** |
| remedy changes a default, an option, a hyperparameter default | `AskUserQuestion` |
| remedy changes a shared surface | `design-gate` |
| only a training can decide | `AskUserQuestion` with hypothesis, variable under test, reference run, decision rule (task metric on which split at which step/checkpoint ⟹ confirmed / refuted / undecided), stopping point, cost |
| the test is not measurable (several changes at once, no clean reference, metric redefined, code mismatch) | **no button**: explain in chat what is confounded and what cannot be concluded, give the isolating alternative and its cost, ask the developer to *type* that they impose it; proceed only on that typed imposition and record it in the run's `analysis.md` |

## 6. After the answer

- Implement only the validated pieces. A piece implied but not asked is not validated.
- Before a tactical training starts: confirm the tree differs from the reference by the tested
  variable only (`git diff <reference effective commit> -- src/`), same seed, same dataset
  parameters, and name the checkpoints/steps at which the decision rule will be read.
- When the run has data: `analyze-run` / `compare-runs`, evaluation of the named checkpoints,
  apply the decision rule as written beforehand, and record the verdict — including refutation —
  in the run note.
