# Plan — per-step $\Delta t$ tensor fed by the datasets

## Status

`validated`, 2026-12-12 (drafted 2026-12-11). Developer decided (verbatim): « je veux revenir vers la vraie définition du
LTC : plus de delta_t constant dans le constructeur pour le AbstractLiquidRecurrent mais que son
forward (et donc celui de la cell) prenne un Tensor t en plus de l'input i. les dataset doivent
retourner par défaut le tensor t entre deux pas de temps calculé avec les données si disponible,
sinon une constante liée au dataset ».
Not decided: see **Open pieces**.

## Why

Paper (`docs/ltc_formulation.md` §Paper): the fused solver steps by the elapsed time between two
samples, irregular $\Delta t$ allowed. Code at `8b965bb`: one constant $\Delta t$ (`--delta-t`,
default `1.0`) injected into `LiquidCell.__init__` through every recurrent constructor and
factory — recorded deviation « time: constant $\Delta t$ for every sample of every sequence ».
No run measurement carries this; it is a fidelity change.

Data facts (code + `notebooks/`):

| dataset | time information in the data | $\Delta t$ source |
|---|---|---|
| `household_power` | `Date`, `Time` columns (1-min sampling, gaps where rows with `?` are dropped), currently dropped | computed from timestamps |
| `motion_sense` | none (row index only), device at 50 Hz | constant $1/50$ s |
| `brain_activity` | none in `*_eeg.pt`; notebook slices contiguous 200 Hz EEG | constant $1/200$ s |
| `bfrb`, `bfrb_features` | none in `*.pth`; `sequence_counter` regular | constant (rate to confirm, CMI sensor) |

## Design

```mermaid
flowchart LR
  D["Dataset.__getitem__<br/>(i, Δt, y)"] --> C["collate_fn<br/>left-pad i with 0, Δt with 0"]
  C --> F["AbstractLiquidRecurrent.forward(i, Δt)"]
  F --> P["_process_input(i, Δt)<br/>→ (u, Δt')  encoder resamples time"]
  P --> L["loop k: x ← cell(x, u[:,k], Δt'[:,k])"]
  L --> O["_output_processing / _sequence_processing"]
  classDef new fill:#fde,stroke:#a36
  class D,C,F,P,L new
```
Legend: pink = node whose signature changes; arrows = data flow at one forward.

Cell, per batch element $b$, input step $k$, $L$ = `--unfolding-steps`:

$$x \leftarrow \frac{x + \tfrac{\Delta t_{b,k}}{L}\, f \odot A}{1 + \tfrac{\Delta t_{b,k}}{L}\,(1/\tau + f)}, \quad L \text{ times}$$

$\Delta t \in \mathbb{R}^{B \times T}_{\ge 0}$; $\Delta t_{b,k}$ = time elapsed between input $k-1$
and input $k$ of sequence $b$. Padding step: $\Delta t = 0$ ⟹ $x$ unchanged (exact identity —
the padded zeros no longer drive the state, unlike now).

Strided encoder (brain_activity: causal conv, stride 2, `nb_layers` layers): output step $j$ of a
layer spans inputs $2j-1, 2j$ ⟹ $\Delta t'_j = \Delta t_{2j-1} + \Delta t_{2j}$ (elapsed time
preserved, $\sum_k \Delta t'_k = \sum_k \Delta t_k$). CLS token step: $\Delta t_{cls} = 1$ (P4).

Shared surfaces (G1), proposed signatures:

```python
class LiquidCell(nn.Module):
    def __init__(self, neuron_number: int, input_size: int, unfolding_steps: int,
                 activation_function: Callable[[th.Tensor], th.Tensor]) -> None
    def forward(self, x_t: th.Tensor, input_t: th.Tensor, delta_t: th.Tensor) -> th.Tensor
    # delta_t: (batch,)

class AbstractLiquidRecurrent[T]:
    def __init__(self, neuron_number, input_size, unfolding_steps, activation_function) -> None
    def forward(self, i: T, delta_t: th.Tensor) -> th.Tensor          # delta_t: (batch, time)
    def _process_input(self, i: T, delta_t: th.Tensor) -> tuple[th.Tensor, th.Tensor]

class AbstractLiquidRecurrentFactory[T]:
    def get_recurrent(self, neuron_number, unfolding_steps, act_fn) -> AbstractLiquidRecurrent[T]

# data/sample.py
class Sample[T](BaseModel):           # frozen, arbitrary_types_allowed
    input: T
    delta_t: th.Tensor                # (time,), nominal periods
    target: th.Tensor

class Batch[T](BaseModel):            # frozen, arbitrary_types_allowed
    input: T
    delta_t: th.Tensor                # (batch, time), nominal periods
    target: th.Tensor

class AbstractDataset[T]:
    def __getitem__(self, index: int) -> Sample[T]
    def collate_fn(self) -> Callable[[list[Sample[T]]], Batch[T]]
    def to_device(self, batch: Batch[T], device: th.device) -> Batch[T]   # concrete
    @abstractmethod
    def _input_to_device(self, data: T, device: th.device) -> T

# train.py / predict.py
batch = dataset.to_device(batch, device)
out = ltc(batch.input, batch.delta_t)
loss = loss_fn(out, batch.target, "batchmean")
```

`ModelOptions.delta_t` and CLI `--delta-t` removed.

## Validated pieces

- **P1 unit of $\Delta t$** (2026-12-11, developer chose « Période nominale »): $\Delta t$ =
  elapsed time / nominal sampling period of the dataset; regular step = 1 (same regime as the old
  `--delta-t=1`); household_power gap of 3 min = 3. No $\tau$ re-initialisation needed.
- **P2 transport of $\Delta t$** (2026-12-11, developer: « un pydantic BaseModel qui contient les
  3 »): the dataset item is one pydantic `BaseModel` holding input, $\Delta t$, target (replaces
  the proposed triplet). Exact class, generic parameter, batch type and device move: to put
  through `design-gate` before step 4.

- **P3 $\Delta t$ through encoders** (2026-12-11, after seeing the code, developer chose « Oui,
  bloc possède Δt »): `CausalConvBlock.forward(u, delta_t) -> tuple[Tensor, Tensor]`,
  $\Delta t'_j = \Delta t_{2j-1} + \Delta t_{2j}$ ($\Delta t_{-1} = 0$), implemented as
  `th_f.pad(delta_t, (1, 0)).unfold(-1, 2, 2).sum(-1)`;
  `_process_input(i, delta_t) -> tuple[Tensor, Tensor]`.
- **P4 $\Delta t_{cls}$** (2026-12-11, developer chose « Fixe = 1 période »): constant 1, no
  parameter (brain_activity, bfrb).
- **P5 CLI** (2026-12-11, developer chose « Supprimée »): `--delta-t` and `ModelOptions.delta_t`
  removed, no override key.
- **P6 padding** (2026-12-11, developer chose « Δt = 0 »): padded steps get $\Delta t = 0$ ⟹ cell
  is the identity on them.

- **P2b item / batch types** (2026-12-12, developer chose « Sample[T] + Batch[T] »): two frozen
  pydantic generics in `data/sample.py`, signatures in **Design**.
- **P2c device move** (2026-12-12, developer chose « Template dans le dataset »): concrete
  `AbstractDataset.to_device` moves `delta_t` and `target`, delegates `input` to abstract hook
  `_input_to_device`; the 5 datasets rename their `to_device` body to `_input_to_device`; no
  target move left in train/predict. Validated preview was written on `Sample[T]`; with P2b it
  applies to `Batch[T]` (type substitution only).
- **P7 first step** (2026-12-12, developer chose « 1 période »): $\Delta t_0 = 1$.

## Open pieces

- **P8 default collate** (G1): `collate_fn` must now return `Batch[T]` for every dataset;
  household_power, motion_sense, brain_activity have none today (torch default). Options: concrete
  base `collate_fn` stacking `input` with `default_collate`, `delta_t` and `target` with
  `th.stack` (bfrb siblings override) / abstract `collate_fn` implemented by each dataset. Ask in
  phase 3 before step 4.
- **P4 $\Delta t_{cls}$ of the CLS step** (G3, brain_activity, bfrb): learned positive scalar /
  one nominal period.
- **P5 CLI** (G2): `--delta-t` removed, no override / dataset key `-dp delta_t=<float>` forcing a
  constant.
- **P6 padding $\Delta t = 0$** (G3): identity on padded steps / keep a non-zero $\Delta t$.

## Steps

1. `networks/liquid_cell.py`: `LiquidCell` drops `delta_t`, `forward(x_t, input_t, delta_t)`,
   `delta_t` broadcast `(batch, 1)`. Verify: `tests/test_networks.py::test_cell`.
2. `networks/abstract_recurent.py`: constructor and factory drop `delta_t`; `forward(i, delta_t)`;
   `_process_input` per P3. Verify: shape tests.
3. `networks/recurrents/*`: every head and factory; brain_activity Δt resampling + CLS per P3/P4;
   bfrb CLS per P4.
4. `data/sample.py` (new), `data/abstract_dataset.py`, `data/datasets/*`: `Sample`/`Batch`,
   `to_device` template, collate per P8; Δt per the **Why** table, P1 and P7 (first step 1);
   bfrb collates left-pad Δt with 0 (P6); household_power keeps `Date`/`Time` to compute
   $\Delta t_k = (s_k - s_{k-1}) / 60\,\text{s}$.
5. `train.py`, `predict.py`: `batch = dataset.to_device(batch, device)`,
   `ltc(batch.input, batch.delta_t)`, loss/metrics on `batch.target`.
6. `options.py`, `__main__.py`: remove `delta_t` per P5.
7. `tests/`: parametrised tests — cell with Δt tensor; Δt = 0 ⟹ $x$ unchanged; recurrent shapes
   with Δt; brain_activity $\sum \Delta t'$ preserved; a dataset-free collate test for padding.
8. Docs: `docs/ltc_formulation.md` (row *solver*, row *time*, deviation removed),
   `docs/ARCHITECTURE.md` (flows, signatures), `docs/USAGE.md` (`--delta-t` row, per-dataset Δt),
   `README.md` (option list), `docs/decisions.md` (row « Δt from the data », lifts 2025-08-25).
9. `final-check`; disposable smoke run per dataset available locally (scratchpad MLflow).

## Evaluators

- E1 unit: Δt = 0 ⟹ `cell(x, u, 0) == x` exactly; constant Δt = c ⟹ output identical to the
  `8b965bb` cell built with `delta_t=c` (same seed) — proves no regression of the regular case.
- E2 unit: brain_activity encoder, $\sum_k \Delta t'_k = \sum_k \Delta t_k$ per sequence.
- E3 data: script under 1 min printing per dataset min / median / max of Δt on a few hundred
  items (household_power must show the gaps).
- Decision rule: E1–E3 pass ⟹ step done. Task-metric effect on any dataset = G4 training run,
  launched by the developer, not part of this plan.

## Out of scope

- Re-initialising $\tau$ to the new time unit (only if P1 = seconds makes it necessary — then a
  G3 piece of its own).
- Explicit $t$ input to $f$ (paper's $f(x, I, t, \theta)$).
- Any training run.
