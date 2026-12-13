# Plan — replace the TaskType registries by an Abstract Factory

## Status

`validated` — 2026-12-13. The developer: « c'est clairement une factory déguisée. Je veux qu'on le
remplace par ce design pattern ». Decided: shape = composed Abstract Factory; `ModelOptions`
exposes the task factory. Nothing open.

## Why

`networks/__init__.py` maps each `TaskType` to three related products through three parallel
dicts (`_MODEL_DICT` → recurrent factory, `_LOSS_DICT` → loss, `_TASK_METRIC_DICT` → metric)
behind `get_model_constructor`, `get_loss_function`, `get_task_metric`. A task type is a family
of products: Abstract Factory. Pure refactor: no behaviour, loss, metric or CLI change.

## Design

```mermaid
classDiagram
    class BaseFactory
    class AbstractTaskFactory {
        <<abstract>>
        get_recurrent(neuron_number, unfolding_steps, act_fn) AbstractLiquidRecurrent
        get_loss_function() LossFunctionType
        get_task_metric() AbstractTaskMetric
    }
    class ComposedTaskFactory
    class RegressionTaskFactory
    class AbstractLiquidRecurrentFactory
    class ModelOptions {
        get_model() AbstractLiquidRecurrent
        get_task_factory() AbstractTaskFactory
    }
    BaseFactory <|-- AbstractTaskFactory
    AbstractTaskFactory <|-- ComposedTaskFactory
    ComposedTaskFactory <|-- RegressionTaskFactory : 8 siblings
    ComposedTaskFactory *-- AbstractLiquidRecurrentFactory : builds from config
    ModelOptions ..> AbstractTaskFactory : get_task_factory(task_type)(model_parameters)
```
Legend: `<|--` inherits; `*--` owns (built in constructor); `..>` creates.

New module `src/liquid_networks/networks/tasks.py` holds `TaskType` (moved, re-exported by
`networks/__init__`), the hierarchy, and the registry:

```python
class AbstractTaskFactory(BaseFactory, ABC):
    @abstractmethod
    def get_recurrent(self, neuron_number: int, unfolding_steps: int,
                      act_fn: Callable[[th.Tensor], th.Tensor]) -> AbstractLiquidRecurrent: ...
    @abstractmethod
    def get_loss_function(self) -> LossFunctionType: ...
    @abstractmethod
    def get_task_metric(self) -> AbstractTaskMetric: ...

class ComposedTaskFactory(AbstractTaskFactory):
    def __init__(self, config: dict[str, str],
                 recurrent_factory: Callable[[dict[str, str]], AbstractLiquidRecurrentFactory],
                 loss_fn: LossFunctionType,
                 task_metric: Callable[[], AbstractTaskMetric]) -> None: ...
    # stores recurrent_factory(config), loss_fn, task_metric as self.__x; get_task_metric() returns a fresh instance

class RegressionTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(config, LiquidRecurrentFactory, mse_loss_time_series, RegressionMetric)

_TASK_FACTORY_DICT: Final[dict[TaskType, type[AbstractTaskFactory]]]
def get_task_factory(task_type: TaskType) -> type[AbstractTaskFactory]
```

The 8 concrete factories (recurrent factory, loss, metric — same mapping as today):

| class | `TaskType` | recurrent factory | loss | metric |
|---|---|---|---|---|
| `RegressionTaskFactory` | regression | `LiquidRecurrentFactory` | `mse_loss_time_series` | `RegressionMetric` |
| `PositiveRegressionTaskFactory` | positive_regression | `SoftplusLiquidRecurrentFactory` | `mse_loss_time_series` | `RegressionMetric` |
| `ClassificationTaskFactory` | classification | `LiquidRecurrentFactory` | `cross_entropy_time_series` | `ClassificationMetric` |
| `MultiLabelsTaskFactory` | multi_labels | `SigmoidLiquidRecurrentFactory` | `mse_loss_time_series` | `RegressionMetric` |
| `LastClassificationTaskFactory` | last_classification | `LastLiquidRecurrentFactory` | `cross_entropy` | `ClassificationMetric` |
| `BrainActivityTaskFactory` | brain_activity | `BrainActivityLiquidRecurrentFactory` | `kl_div` | `SoftClassificationMetric` |
| `BfrbTaskFactory` | bfrb | `BfrbLiquidRecurrentFactory` | `cross_entropy` | `ClassificationMetric` |
| `BfrbFeaturesTaskFactory` | bfrb_features | `BfrbFeaturesOnlyLiquidRecurrentFactory` | `cross_entropy` | `ClassificationMetric` |

`ModelOptions` (`options.py`):

```python
def get_model(self) -> AbstractLiquidRecurrent:
    return self.get_task_factory().get_recurrent(
        self.neuron_number, self.unfolding_steps, get_activation_fn(self.activation_function))
def get_task_factory(self) -> AbstractTaskFactory:
    return get_task_factory(self.task_type)(self.model_parameters)
```
`ModelOptions.get_loss_function` and `ModelOptions.get_task_metric` are removed.

Removed from `networks/__init__`: `ModelFactoryConstructor`, `_MODEL_DICT`, `_LOSS_DICT`,
`_TASK_METRIC_DICT`, `get_model_constructor`, `get_loss_function`, `get_task_metric`. Kept:
`ActivationFunction`, `_ACT_FN_DICT`, `get_activation_fn` (not task-dependent).
`networks/__init__` exports `TaskType`, `AbstractTaskFactory`, `get_task_factory`.

## Validated pieces

- G1 shape (2026-12-13): « Abstract Factory composée » — `AbstractTaskFactory` +
  `ComposedTaskFactory` + 8 subclasses calling `super().__init__`; recurrent factories untouched;
  one registry. Rejected: putting loss/metric on `AbstractLiquidRecurrentFactory`.
- G1 `ModelOptions` surface (2026-12-13): « Exposer la factory » — `get_task_factory()` replaces
  `get_loss_function()` / `get_task_metric()`; `get_model()` stays; train/predict call the
  factory.

## Open pieces

None.

## Steps

1. `networks/tasks.py`: move `TaskType` there, add hierarchy + registry. `networks/__init__`:
   re-export, delete the removed names. Verify: `uv run python -c "import liquid_networks"`.
2. `options.py`: `get_task_factory`, rewrite `get_model`, delete the two delegators.
3. `train.py`, `predict.py`: `task_factory = model_options.get_task_factory()` once; use
   `task_factory.get_loss_function()` and `task_factory.get_task_metric()` (each evaluation
   still gets a fresh metric).
4. Tests: `tests/test_task_metrics.py::test_registry_fresh_instance` and
   `tests/test_losses.py::test_brain_activity_loss_soft_targets` go through
   `get_task_factory(task_type)({})`; new `tests/test_tasks.py` parametrised over `TaskType`:
   every type has a factory, its metric is a fresh `AbstractTaskMetric` instance, its loss is the
   one of the table above.
5. `docs/ARCHITECTURE.md`: module table (`networks/tasks` row, `networks/__init__` row), the
   `TaskType` table (also fix its stale `brain_activity` loss: code uses `kl_div`, doc says
   `cross_entropy`), mention of `ModelOptions.get_task_metric` (~line 203) → task factory, a
   class diagram of the task factory hierarchy. `docs/USAGE.md`: no change (CLI unchanged) —
   check.
6. Skill `final-check`.

## Evaluators

Pure refactor, no learning effect. Decision rule: `final-check` green and the new
`tests/test_tasks.py` asserting the table mapping ⟹ done. Disposable smoke run (scratchpad,
sqlite MLflow) of one task type for a few steps + `predict` on its checkpoint: runs without
error ⟹ wiring OK.

## Out of scope

- `ActivationFunction` registry.
- `data/__init__` `get_dataset_constructor` (same « disguised factory » shape on the dataset
  side; symmetry question for a later change).
- Coupling of `TaskType` to datasets (`AbstractDataset.task_type`).
