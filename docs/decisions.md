# Decisions register

Audience: Claude. Normative. Loaded by `ml-hypothesis` (step 2) and before any proposal of a
remedy, lever or design. Each entry is a decision of the project owner. **Refused** ⟹ never
re-proposed unless new evidence is stated first and the owner re-opens it. **Lifted** ⟹ the earlier
refusal no longer binds, within the stated scope. Add an entry the moment a lever is refused or
lifted. Public file: no names, no quotes from conversations — state the reason and scope only.
Entries before 2026-12-11 are reconstructed from commit subjects; their scope is what the commit
did, nothing more.

| date | lever / design | status | words / scope |
|---|---|---|---|
| 2025-08-23 | factories for models and datasets, configured by `key=value` parameters | validated | `-mp` / `-dp` CLI options |
| 2025-08-24 | random initialisation of the cell weights + global seed | validated | $\mathcal{N}(0, 0.1^2)$, `--seed` |
| 2025-08-24 | $\tau$ through a softplus | validated | positivity by reparametrisation |
| 2025-08-25 | $\Delta t$ as a hyperparameter | lifted 2026-12-12 | `--delta-t`; replaced by $\Delta t$ from the data |
| 2025-08-28 | cosine-annealing learning-rate scheduler | refuted | no effect observed; removed |
| 2025-08-31 | $A$ initialised to ones | validated | |
| 2025-09-10 | $\tau = \operatorname{softplus}(\rho) + \varepsilon$ | validated | $\varepsilon = 10^{-3}$ |
| 2026-10-17 | project managed by `uv`, `src/` layout | validated | Python 3.14 |
| 2026-12-11 | judge of a run: task metrics on held-out data via `predict` | validated | training-loop metrics, `valid_loss` included, are indicators |
| 2026-12-11 | runs tracked on an MLflow server (`MLFLOW_TRACKING_URI`) | validated | analysis tooling reads the server, no local `mlruns/` |
| 2026-12-11 | task metrics as `AbstractTaskMetric` accumulators per `TaskType`, returned in `Evaluation` | validated | classification: accuracy, macro-F1, per-class recall; `brain_activity`: mean KL + accuracy; regression and `multi_labels`: MSE, MAE, $R^2$; logged `eval_*` by `predict`, `valid_*` by `train` |
| 2026-12-11 | `brain_activity` loss: $KL(q \,\|\, \operatorname{softmax} z)$ on logits | validated | replaces `cross_entropy`, whose 1-D target assert (2025-08-28) rejected the `(B, 6)` soft targets; same gradient as soft cross-entropy, value equals the task metric `kl_div` |
| 2026-12-12 | per-step $\Delta t$ from the data, passed to `forward(i, delta_t)` | validated | unit = nominal sampling period of the dataset; timestamps when available (`household_power`), else 1; first step 1; padding 0; strided conv sums $\Delta t$ per stride window; CLS step 1; items and batches as pydantic `Sample` / `Batch`; `--delta-t` removed |
| 2026-12-27 | `household_power` inputs standardized with constants in the dataset | validated | mean and std of the full UCI file; target in kW |
| 2026-12-27 | `fit_input` on `AbstractLiquidRecurrent` (model fitted on the train inputs before step 0) | refused | judged unclean; the model stays unaware of input statistics |
| 2026-12-27 | `GroupNorm(1, C)` in the `bfrb` grid encoder; `LayerNorm(C)` per time step in `CausalConvBlock` | validated | one group per channel erased the $1 \times 1$ map and leaked the future |
| 2026-12-27 | attention pooling weights multiplied by $\Delta t$; `_sequence_processing` receives `delta_t` | validated | padding weighs 0 |
| 2026-12-27 | train / held-out split owned by the dataset factory | validated | `get_train_dataset`, `get_held_out_dataset`; `load_train` removed; `predict` reads held-out data |
| 2026-12-27 | dependencies unused by `src/` in the group `notebooks` | validated | jupyter, torchaudio |
