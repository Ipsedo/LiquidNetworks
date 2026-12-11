---
name: compare-runs
description: Compare several LiquidNetworks training runs logged in MLflow from their analyses, accounting for code differences (effective commits, diff excluding comments) and params differences, then write .claude/knowledge/comparisons/<date>_<runs>.md. Use for « compare X et Y », « X vs Y », « est-ce que le changement X a servi », « lequel est le meilleur ».
---

# Run comparison

Input: two or more MLflow runs (names or ids), **reference first**, optionally the question asked
(« le softplus sur τ a-t-il servi ? »).
Output: `.claude/knowledge/comparisons/<YYYY-MM-DD>_<slug-of-the-question>.md` + a chat summary.

**Training-loop metrics only** (`docs/ml_method.md` M7): nothing read here supports « bon /
meilleur »; « lequel est le meilleur » is answered on task metrics from `predict` on the same
held-out data, same checkpoint rule for every run (launch gated by `CLAUDE.md` G7).

Role: establish facts, expose options; the developer decides. Vocabulary (confound, noise floor,
structural effect): `docs/ml_method.md`.

## 1. One up-to-date analysis per run

For each run whose `<kdir>/analysis.md` (run folder of the knowledge base, CLAUDE.md) is missing
or older than its last metric (the comparison script reports it), apply `analyze-run` first. Then
read every `analysis.md`: they hold the confirmed effective commit, what each run tests, and known
traps.

## 2. Comparative tables

From the repo root:

```shell
uv run python .claude/skills/compare-runs/scripts/compare_runs.py <ref> <run2> [<run3> …] [--step 1000] [--half-width 200] [--columns loss_smoothed,valid_loss,grad_norm]
```

Reuses `analyze-run/scripts/ltc_run.py`. Prints: state, last step and throughput of each run,
estimated effective commit, differing params, code diff excluding comments between consecutive
runs (in the given order), metrics present in only one run, means **at equal step** (window
±half-width), minima, state of each `analysis.md`.

## 3. Inventory every difference

A comparison is worth exactly what is known about what differs. For each pair:

- **params**: every differing key (seed, neuron_number, unfolding_steps, delta_t,
  activation_function, model/dataset parameters, batch_size, learning_rate…);
- **code**: read the real diff between effective commits (`git diff <a> <b> -- <file>`); cell
  and solver, head, loss, dataset preprocessing first;
- **outside git**: uncommitted code at launch, relaunched run under a reused name (`<kdir>/run.md`
  and `analysis.md`);
- **data**: same dataset files and split for every run (`train_dataset_path`,
  `valid_dataset_path`);
- **metrics**: a metric whose definition changed between the commits
  (`git log -S'"<name>"' <a>..<b>`) is not comparable as is — say it.

More than one difference ⟹ **confounded**: attribute the gap to none of them. If the developer
needs the attribution, the isolating control run is a tactical training (gate G4).

## 4. Compare honestly

- **Equal step** at equal batch size; otherwise equal examples seen or wall-clock. Never beyond
  the last step of the least advanced run; flag running runs.
- **Noise floor** (n = 1 seed per config): unknown until two runs differ by the seed only; until
  then a gap is established only when held over the whole trajectory and larger than the slice
  sd of both runs.
- **Structural vs noise**: an effect mechanically imposed by the code (a clamp, a positivity
  reparametrisation, a reduction change) is established by reading the code; everything else must
  beat the noise floor.
- `loss_smoothed` lags by its window; `valid_loss` is sparse (every `--eval-every`): compare its
  points at the same steps only.
- Read `.claude/knowledge/INDEX.md` and the run notes: no refused lever re-proposed.
- If the training metrics cannot decide and an evaluation can, ask to run it (`predict` on the
  matching checkpoints of each run, same dataset, same split; launch gated by `CLAUDE.md` G7).

## 5. Write the comparison

`.claude/knowledge/comparisons/<YYYY-MM-DD>_<slug>.md`, English:

1. **Runs**: state, last step, effective commit, throughput.
2. **Differences**: params, code (summary of the real diff), outside git, data, metrics; confounds.
3. **Table at equal step** of the metrics that answer the question (not every metric).
4. **Trajectories**: breaks, minima, drifts (where each run breaks away); each break cross-read
   on every metric (`analyze-run` §4 « Cross-reading »).
5. **Verdict** per question: established / within noise / undecided, with numbers.
6. **To decide**: what it would take (evaluation of named checkpoints, control run isolating one
   variable) — options, not decisions.

Then a short chat summary linking the file.
