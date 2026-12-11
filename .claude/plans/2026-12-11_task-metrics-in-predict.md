# Plan — task metrics in predict

## Status

`validated` — 2026-12-11. Decided by the developer: build the instrument of M7 (« Oui, plan », in answer
to « Faut-il lancer le plan pour ajouter les métriques de tâche à predict ? »). Every piece answered
the same day (see Validated pieces).

## Why

- M7 (`docs/ml_method.md`) makes task metrics on held-out data the only judge of a run, but
  `predict` (`src/liquid_networks/predict.py`) logs only `eval_loss`, and only `bfrb_features`
  exports its predictions (`NoPredictionRegister` for the other datasets). No run can be judged.
- Target formats (read 2026-12-11 in the datasets and `notebooks/`):
  - `household_power`: next-step `Global_active_power`, raw units (kW), `(B, T, 1)`;
  - `motion_sense`: one activity index per window, `(B,)` long;
  - `brain_activity`: **soft targets**, vote distribution over 6 classes normalised to sum 1
    (`extract_human_brain_activity_eegs.ipynb`), `(B, 6)` float;
  - `bfrb`, `bfrb_features`: one gesture index per sequence, `(B,)` long, 18 classes.
- No dataset exists yet for `regression`, `classification`, `multi_labels`.

## Design

```mermaid
flowchart LR
    subgraph predict.py
        L[DataLoader batch] --> M[model forward, no_grad]
        M --> LF[loss_fn sum]
        M --> TM[AbstractTaskMetric.add per batch]
        LF --> R
        TM --> R["Evaluation(loss, task)"]
    end
    O[ModelOptions.get_task_metric] --> TM
    G[networks registry _TASK_METRIC_DICT by TaskType] --> O
    R --> F1[predict: mlflow eval_*]
    R --> F2[train: mlflow valid_*]
```

Legend: rectangles = code units; arrows = data flow.

Candidate metrics, $N$ examples, $C$ classes, $\hat y$ = predicted class (argmax of logits),
$n_{ij}$ = confusion counts (true $i$, predicted $j$):

$$\text{acc} = \frac{1}{N}\sum_k \mathbb{1}[\hat y_k = y_k], \qquad F1_{macro} = \frac{1}{C}\sum_i \frac{2\,n_{ii}}{\sum_j n_{ij} + \sum_j n_{ji}}$$

Soft targets $q_k$, prediction $p_k = \operatorname{softmax}(z_k)$:
$\overline{KL} = \frac{1}{N}\sum_k \sum_c q_{k,c} \log\frac{q_{k,c}}{p_{k,c}}$ (Kaggle HMS metric).
Regression over all $M$ target elements: $\text{MSE} = \frac{1}{M}\sum (\hat y - y)^2$,
$\text{MAE} = \frac{1}{M}\sum |\hat y - y|$, in target units.

## Validated pieces

Answers of 2026-12-11 (developer's choices verbatim in quotes).

- **P1 (G3)** single-label classification (`classification`, `last_classification`, `bfrb`,
  `bfrb_features`): accuracy + macro-F1 + one recall per class, logged as `recall_<i>` with $i$
  the class index (« + rappel par classe »). `(B, T, C)` outputs: every time step is an example.
  A class absent from the targets has no recall (key omitted); its $F1_i$ counts in the macro
  mean only if it was predicted or present.
- **P2 (G3)** `brain_activity` (soft targets): $\overline{KL}$ per example + accuracy of
  $\arg\max p$ against $\arg\max q$ (« KL + accuracy »). Terms with $q_{k,c} = 0$ contribute 0.
- **P3 (G3)** regression (`regression`, `positive_regression`): MSE + MAE + $R^2$ per target
  element, target units (« MSE + MAE + R² »), streamed:
  $R^2 = 1 - \frac{SSE}{\sum y^2 - (\sum y)^2 / M}$.
- **P3 bis (G3)** `multi_labels`: same as regression (« Comme la régression »).
- **P4 (G2)** training logs the validation task metrics as `valid_<name>` at the steps of
  `valid_loss` (« Oui, valid_* »); `predict` logs `eval_<name>`.
- **P5 (G1)** accumulators (« Accumulateurs »):
  ```python
  # networks/task_metrics.py
  class AbstractTaskMetric(ABC):
      @abstractmethod
      def add(self, outputs: th.Tensor, targets: th.Tensor) -> None: ...
      @abstractmethod
      def results(self) -> dict[str, float]: ...

  class ClassificationMetric(AbstractTaskMetric): ...
  class SoftClassificationMetric(AbstractTaskMetric): ...
  class RegressionMetric(AbstractTaskMetric): ...

  # networks/__init__.py
  def get_task_metric(task_type: TaskType) -> AbstractTaskMetric: ...  # fresh instance per call

  # options.py
  class ModelOptions(BaseModel):
      def get_task_metric(self) -> AbstractTaskMetric: ...
  ```
- **P5 bis (G1)** typed result (« Valeur typée Evaluation »), in `predict.py`; with P5 the
  `task_metric` parameter is a fresh `AbstractTaskMetric` per call (the option preview showed
  `TaskMetricFunction`, the function variant refused in P5):
  ```python
  @dataclass(frozen=True)
  class Evaluation:
      loss: float
      task: dict[str, float]

  def model_predict_on_dataset[T](
      ltc: AbstractLiquidRecurrent[T],
      valid_dataset: AbstractDataset[T],
      batch_size: int,
      device: th.device,
      loss_fn: LossFunctionType,
      task_metric: AbstractTaskMetric,
      dataloader_workers: int,
      callback_batch_iter: Callable[[int, int], None] | None = None,
      prediction_output_folder: str | None = None,
  ) -> Evaluation:
  ```
  The two pre-existing optional parameters stay as they are (doctrine scope: not touched by
  this Feature).

## Open pieces

None. A deviation found while coding (e.g. a target shape that does not fit an accumulator) is a
new gate question.

## Steps

1. `networks/task_metrics.py`: the three accumulators; `_TASK_METRIC_DICT: Final[dict[TaskType,
   Callable[[], AbstractTaskMetric]]]` + `get_task_metric` in `networks/__init__.py`
   (`classification`, `last_classification`, `bfrb`, `bfrb_features` → classification;
   `brain_activity` → soft classification; `regression`, `positive_regression`, `multi_labels` →
   regression). Unit tests in `tests/test_task_metrics.py`.
2. `ModelOptions.get_task_metric` — `options.py`.
3. `Evaluation` + `model_predict_on_dataset` feeds `task_metric.add` per batch, returns
   `Evaluation`; `predict_main` logs `eval_loss` and `eval_<name>` — `predict.py`.
4. `train.py`: `valid_loss` from `Evaluation.loss`, `valid_<name>` from `Evaluation.task`,
   fresh `model_options.get_task_metric()` per evaluation.
5. Docs: `docs/USAGE.md` (logged metrics), `docs/ARCHITECTURE.md` (module table, flow),
   `docs/ml_method.md` (Task metric: remove « logs only `eval_loss` »).
6. `final-check`.

## Evaluators

- Unit tests (decision rule: all pass): perfect predictions ⟹ acc = F1 = 1, KL = 0, MSE = MAE = 0;
  a hand-computed $3 \times 3$ confusion matrix ⟹ the hand-computed macro-F1; a class never
  predicted counts $F1_i = 0$; batch split invariance (one batch of $2n$ = two batches of $n$);
  `(B, T, C)` outputs flattened over time.
- Smoke (scratchpad, free): train 20 steps on a synthetic dataset, `predict` on `ltc_0.pt`,
  metrics logged to a scratchpad sqlite MLflow; untrained accuracy near the trivial floor.

## Out of scope

- Random initial state $x(0)$ at evaluation (`docs/ltc_formulation.md`): metrics stay stochastic
  across passes; a separate G3 question.
- Prediction exports for the datasets with `NoPredictionRegister`.
- `motion_sense` validation leak (`load_train` shared by train and valid) and `bool(str)` parsing
  of `-dp` keys: separate fixes.
