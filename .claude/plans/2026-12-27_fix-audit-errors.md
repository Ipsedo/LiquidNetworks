# Fix the errors of the 2026-12-27 audit

## Status

`in progress`, 2026-12-27; every piece is validated. Developer: « corrige les 7 erreurs, le --seed pour le predict,
lehousehold_power pas normalisé et le groupnorm dans le causalconvblock. Ensuite : les typing.Type
en type, les alias de types, les guillemets inutiles, les modernisation facultatives (toutes), et
créé un groupe spécial pour les dépendances pas utilisée par src/ ». Nothing left undecided.

## Why

Measured on `ded5bbb` with synthetic tensors (no run, no checkpoint involved):

| # | error | measurement |
|---|---|---|
| 1 | `BfrbLiquidRecurrent` grid encoder: `GroupNorm(C, C)` on a 1×1 map outputs 0 | two unrelated grids: outputs equal within 8e-7 |
| 2 | `notebooks/read_bfrb_data.ipynb` sorts `sequence_counter` as text | order 0, 1, 10, 11, 2 |
| 3 | same notebook casts acc / rot / thm to int | 0.71 → 0 |
| 4 | `collate_fn` of both BFRB datasets is a local closure, not picklable; Python 3.14 starts workers by forkserver | `PicklingError` with workers > 0 |
| 5 | `bfrb_features` attention pooling weights padded steps | logit 0: 0.20 → 0.30 with 100 padded steps |
| 6 | `motion_sense` `load_train` applies to train and valid; `predict` defaults to train | both sets identical |
| 7 | `ModelSaver` never saves the last step | 18 steps: only `ltc_0.pt` |
| 8 | `predict` ignores `--seed` | two passes, two results |
| 9 | `household_power` inputs are raw | 92 % of tanh neurons saturated at init |
| 10 | `CausalConvBlock` `GroupNorm(C, C)` averages over time | a future change of +5 moves past outputs by 1.76 |

## Design

```mermaid
flowchart LR
    K["constants of the UCI file"]:::new --> ST["HouseholdPowerDataset standardizes its inputs"]:::new
    I["household input"] --> ST --> LTC["LiquidCell (unchanged)"]
    CB["CausalConvBlock: LayerNorm(C) per step"]:::new --> LTC
    GE["grid encoder: GroupNorm(1, C)"]:::new --> LTC
    LTC --> AP["attention pooling, weights x delta_t"]:::new
    classDef new fill:#CECBF6,stroke:#534AB7,color:#26215C
```

Legend: purple = new or changed; arrows = data flow.

- Standardisation: $\hat x_c = (x_c - \mu_c) / \sigma_c$, $\mu_c, \sigma_c$ private constants of
  `data/datasets/household_power.py`, population statistics of the full UCI file over the rows with a
  known target (2 049 280 rows); target stays in kW. The validation period is therefore part of them.

  | column | mean | std |
  |---|---|---|
  | Global_reactive_power | 0.123714 | 0.112722 |
  | Voltage | 240.839858 | 3.239986 |
  | Global_intensity | 4.627759 | 4.444395 |
  | Sub_metering_1 | 1.121923 | 6.153030 |
  | Sub_metering_2 | 1.298520 | 5.822025 |
  | Sub_metering_3 | 6.458447 | 8.437152 |
- Attention: $w_t = \Delta t_t e^{s_t} / \sum_k \Delta t_k e^{s_k}$, $h_t$ the state, $s_t$ its score.
- Signatures:
  - `AbstractLiquidRecurrent._sequence_processing(self, outputs: list[th.Tensor], delta_t: th.Tensor) -> th.Tensor`
  - `AbstractDatasetFactory.get_train_dataset(self, data_path: str)`, `.get_held_out_dataset(self, data_path: str)`;
    `PathSplitDatasetFactory[T](AbstractDatasetFactory[T])` with abstract `get_dataset(self, data_path: str)`,
    base of every dataset factory but motion_sense.

No tactical training. Relation to the paper: cell and solver untouched, encoders and heads are this
repo's own. Checkpoints of `bfrb` and `brain_activity` do not load any more; those of
`household_power` load but were trained on raw inputs: evaluate them with the code of their run.

## Validated pieces (developer, 2026-12-27, by question)

- Grid encoder: `nn.GroupNorm(1, c_o, affine=True)` in the three blocks.
- `CausalConvBlock`: `nn.LayerNorm(out_channels)` per time step, after the transpose.
- Attention: weights × $\Delta t$, `_sequence_processing` receives `delta_t`.
- `motion_sense`: split in the factory; `load_train` key removed; valid and `predict` read held-out.
- `household_power`: constants in the dataset (developer: « on peut pas juste mettre des constante »),
  computed on the full UCI file. Replaces the statistics of the train set stored in the checkpoint and
  every model-side design. `fit_input` stays **refused** (« c'est arhci crado »).

## Open pieces

None.

## Steps

1. Networks: norms, attention (`networks/`). Tests: grids change the output; padding does not change
   `bfrb_features`; no past output moves with the future.
2. Data: module-level collates, factory split, `household_power` constants (`data/`, `options.py`). Tests:
   workers = 2; motion_sense sets disjoint in trials; standardized household inputs, raw target.
3. Loop: final checkpoint (`saver.py`, `train.py`), `EvalOptions.seed` (`options.py`, `predict.py`,
   `__main__.py`). Tests: last step saved once; two seeded predicts equal.
4. Notebook `read_bfrb_data.ipynb`: numeric sort, no int cast of acc / rot / thm.
5. Python 3.14: `collections.abc.Callable`, `type`, `type X = …`, unquoted annotations, `pathlib`,
   `@override`, `deque(maxlen=…)`, `p.numel()`.
6. `pyproject.toml`: `jupyter`, `torchaudio` moved to dependency group `notebooks`; `uv lock`.
7. Docs: `ARCHITECTURE.md`, `USAGE.md`, `ltc_formulation.md`, `decisions.md` (refusal of `fit_input` included), `README.md`, skill
   `setup-venv`.

## Evaluators

The tests of steps 1–3: each reproduces its error on `ded5bbb` and passes after the fix. Plus a smoke
run train → predict in the scratchpad. Any failure ⟹ not applied. Effect on task metrics: not
established by this plan.

## Out of scope

Regenerating the BFRB tensors, retraining, the initial 0 in `loss_smoothed`, the split by sequence
instead of by subject in the notebooks.
