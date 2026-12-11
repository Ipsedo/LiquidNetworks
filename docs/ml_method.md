# ML problem-solving method

Audience: Claude. Normative. Loaded by the `ml-hypothesis` skill and by every run analysis
skill. Goal: every claim about why a model fails, and every remedy, is tied to a measurement that
can refute it, at the lowest cost that can refute it.

## Vocabulary

- **Symptom**: an observed metric behaviour (MLflow metric, evaluation result), with its run and
  step.
- **Cause**: a mechanism in the code, the data or the problem formulation that produces the
  symptom. A cause is named as a causal chain, each link observable.
- **Hypothesis**: `cause ⟹ symptom`, stated so that a measurement can contradict it.
- **Remedy**: a change that removes the cause. A change that only moves the symptom is a
  **patch** and is forbidden except as an announced, disposable diagnostic.
- **Evaluator**: the measurement that decides a hypothesis or a remedy. Defined by: metric,
  population (which examples / sequences / checkpoints / split), prediction if true, prediction if
  false, noise floor, cost.
- **Fast evaluator**: an evaluator that needs no training — `predict` on existing checkpoints, an
  offline reading of MLflow metrics or prediction exports, a probe of hidden states, $\tau$, $A$,
  solver denominators or gradients on a checkpoint over a batch, a unit test on a synthetic input
  or an ODE with a known solution, an ablation replayed at inference.
- **Tactical training**: a training run launched to prove or refute a remedy, whatever its
  length.
- **Confound**: two or more differences between the compared conditions, so the effect cannot be
  attributed. Sources: several code changes, code + params, different seed, different dataset
  files or split, different batch size, a metric whose definition changed, uncommitted code, a
  reused run name.
- **Noise floor**: variability between identical configurations except the seed (n = 1 seed per
  run). Unknown until measured; until then only gaps held over the whole trajectory and above the
  slice sd count.
- **Lever**: a change whose effect is established on a **task metric** (M7). A gap on a
  training-loop metric (`loss`, `loss_smoothed`, `valid_loss`, `grad_norm`) or on an intermediate
  indicator ($\tau$ distribution, state norm) is reported as « indicator, task effect not
  established », never as a lever, never as "better".
- **Task metric**: the quality measure of the task on held-out data, logged by `predict` as
  `eval_<name>` (and by `train` as `valid_<name>`), defined in `networks/task_metrics.py` and
  listed per task type in `docs/USAGE.md` « Logged metrics »: accuracy / macro-F1 / per-class
  recall for single-label classification, mean KL + accuracy for `brain_activity` (soft targets),
  MSE / MAE / $R^2$ in target units for `regression`, `positive_regression`, `multi_labels`. Only
  `bfrb_features` exports its predictions (`NoPredictionRegister` elsewhere): a task metric
  outside this list (per sequence length, per time step) is a new evaluator — free to write as a
  scratchpad script that loads the checkpoint and the dataset through `liquid_networks`; adding
  it to `predict` or a prediction register is a G2 Feature.
- **Trivial floor**: the task metric of a predictor that ignores the input (majority class,
  training-set mean, last-value persistence for forecasting). Always the reference for "has it
  learned". `ltc_0.pt` (after one optimiser step) is the untrained-network reference.
- **Paper reference**: the results and formulation of Hasani et al. (2021) as recorded in
  `docs/ltc_formulation.md`; a claim of fidelity is checked there.
- **Structural effect**: imposed mechanically by the code; established by reading the code.
  Everything else must beat the noise floor.

## Invariants

### M1 — No proposal without its fast evaluator

Every proposed cause and every proposed remedy ships with a fast evaluator, written out in full
(metric, population, both predictions, noise floor, cost). A proposal whose evaluator cannot be
stated is not ready to be presented; say what is missing instead.

### M2 — Run the fast evaluator before proposing the remedy

Fast evaluators are Claude's to design, write and read; **launching** one (`predict`, a probe over
a dataset, an offline bench, an analysis script over 1 min) goes through gate G7 of `CLAUDE.md`:
ask first, with duration and clock end time. Reading MLflow metrics and existing exports with a
script under 1 min needs no question. Limits:

- the new measurement touches no shared surface (else `docs/design_doctrine.md` gate) and no
  training code path;
- it changes nothing that a running or future training would see;
- it is reported with its cost and its result, including when it refutes Claude's own
  hypothesis.

Present the hypothesis *with* the evaluator's verdict whenever it can be obtained first.

### M3 — Tactical training is the developer's decision

Any training run, however short, is asked through `AskUserQuestion` before launch, and the
developer launches it. The question carries: the hypothesis, what the fast evaluators already
established, the single variable under test, the reference run, the decision rule (which task
metric on which split at which checkpoint means confirmed / refuted / undecided), the stopping
point, the cost in wall-clock and GPU.

### M4 — One variable, or an explicit imposition

A test must isolate one variable against a reference that differs by that variable only (same
seed, same data, same params otherwise). If the planned change is not measurable — several
changes at once, no valid reference, metric redefined, code mismatch — do not proceed and do not
ask through a button. Write in the chat: what will be confounded, what conclusion becomes
impossible, the isolating alternative and its cost; then ask the developer to **type in the chat
that they impose it**. Only a typed, explicit imposition unlocks it. Record the imposition and the
lost attribution in the run's analysis.

### M5 — Formulation changes are validated piece by piece

Anything that changes how the problem is posed — LTC cell (ODE, solver, $f$, $\tau$, $A$,
initial state), encoder, head, sequence pooling, loss, preprocessing, target — is detailed first
(where it plugs in, what is learned, on which data, which gradients flow where, cost, relation to
the paper) and then asked one explicit question per piece. Approval of a named direction
validates the principle only, never the pieces it implies. A global "do you validate?" does not
count.

### M6 — Remove causes

Before any remedy: name the cause, say how the remedy removes it, and if it does not, say so.
Floors, ceilings, clamps, epsilons, thresholds, coefficients and special cases added to
compensate are patches.

- **Problem before solutions** (« Cherche vraiment la vraie problématique avant, et après on
  réfléchira aux solutions »). While no cause is named as a causal chain with every link
  measured, a report proposes no remedy and nothing that modifies the model; its next step is a
  measurement of the problem: what the model reads, what the gradient says, what differs from the
  reference run that does not show the symptom. A correlation is a lead, never a cause.
- **Intervention on the model at inference** (state reset, clamp, ablation, weight swap): a patch
  whenever it is offered to make the symptom move. It is an evaluator only when it separates two
  causes named beforehand; then announce it as « diagnostic jetable, pas un remède », with the
  named cause each outcome supports.

### M7 — Only the task metrics judge a run

- The words good / better / best / improved / « meilleur », « bon », « progrès » about a run or a
  checkpoint are allowed only on task metrics measured by `predict` on held-out data, against a
  reference checkpoint measured the same way (same dataset files, same split, same checkpoint
  rule), beyond the noise floor. Otherwise write « indicateur (métriques d'entraînement), effet sur
  la tâche non mesuré ».
- `valid_loss` is an indicator: the loss is a surrogate of the task metric (a lower
  cross-entropy can come with a lower accuracy).
- Bad news first: any task metric worse than the reference or at the trivial floor (a class never
  predicted, a regression collapsed to the mean) opens the analysis, before any favourable
  indicator.
- A comparison to the paper's numbers requires the same dataset, split and metric definition as
  the paper; otherwise it is stated as not comparable.

## Procedure

1. **Symptom.** State it with numbers, run, step, and its distance to the trivial floor and to the
   reference run at equal step. Check it is not a measurement artefact (window lag, sparse
   `valid_loss`, a loss reduction changed, post-clipping `grad_norm`).
2. **Prior knowledge.** Read `.claude/knowledge/INDEX.md` and the linked run notes, and
   `docs/decisions.md`. A lever recorded as refused is not re-proposed. A cause recorded as ruled
   out is not re-proposed without new evidence. A design recorded as intended is not challenged
   from the fix.
3. **Candidate causes.** List every mechanism that would produce the symptom, including the
   boring ones: bug, metric artefact, code/run mismatch, data leakage or split, normalisation
   statistics, class imbalance at the trivial floor. Rank by prior and by cost to refute.
4. **Discriminating evaluator.** For each candidate, find the measurement whose outcome differs
   between this cause and its competitors. Prefer the one that eliminates the most candidates per
   unit of cost. Typical instruments:
   - task metric per class / per sequence length / per time step, never a global mean only;
   - distribution of $\tau$, $A$, and of the solver denominator $1 + \Delta t\,(1/\tau + f)$ over
     a batch (stiffness, sign);
   - hidden-state norm along the sequence (saturation, explosion, decay to a fixed point);
   - gradient norm per parameter group and per time step (vanishing through the unrolling);
   - linear probe of the hidden state on the target, with `ltc_0.pt` as reference;
   - ablation at inference: fixed initial state instead of the random one, fewer/more unfolding
     steps on the same weights;
   - synthetic sequence with a known answer (constant input, step input: closed-form LTC
     response);
   - trajectory across checkpoints, never a single checkpoint.
5. **Run it** (M2). Report: established / within noise / undecided, with numbers and counts.
6. **Remedy.** Only for a cause that survived. State how it removes the cause (M6), which
   formulation pieces it touches (M5), its relation to the paper, and its own fast evaluator
   (M1) — ideally the same instrument that exposed the cause, with the predicted change.
7. **Escalate if needed.** If only a training can decide, M3. If it cannot be isolated, M4.
8. **Record.** A fact established about a run goes into that run's `run.md` (knowledge base,
   CLAUDE.md), phrased as fact + evidence + scope. Refuted hypotheses are recorded too.

## Reading discipline

- Compare at equal step and equal batch size; otherwise equal examples seen or wall-clock. Never
  beyond the last step of the least advanced run.
- A single record proves nothing. Require an effect held over several slices or ≥ 3 checkpoints.
- The code that matters is the code *of the run* (effective commit), not the working tree.
- Every quantitative statement carries its run, checkpoint and step.

## Output shape for a proposal (chat, French, concise)

Mathematics is written in LaTeX (`$…$`, `$$…$$`), every symbol defined once: the ODE, the solver
step, the loss, the gradient path, the expected value that makes the argument. Structure is drawn
(visualize widget when available, else Mermaid): where the piece plugs into the network, where
gradients flow and where they are detached, the causal chain from cause to symptom. Never a
formula or an architecture paraphrased in prose.

1. Conclusion in one sentence.
2. Cause, as a chain, with the evidence already measured.
3. Remedy and how it removes the cause; pieces it changes; relation to the paper.
4. Fast evaluator: metric, population, prediction if true / if false, noise floor, cost — and its
   result if already run.
5. What is still undecided, and the gate that applies (M3 question, M4 typed imposition, M5
   per-piece questions).
