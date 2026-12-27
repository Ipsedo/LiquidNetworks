# Architecture

Package `liquid_networks` (`src/liquid_networks/`): a PyTorch implementation of Liquid
Time-Constant networks, task heads per dataset, a CLI with `train` and `predict` modes, MLflow
tracking. Formulation and its deviations from the paper: [`ltc_formulation.md`](ltc_formulation.md).
Commands: [`USAGE.md`](USAGE.md).

## Module graph

Dependencies point downwards only.

```mermaid
flowchart TD
    main["__main__ (CLI)"] --> train
    main --> predict
    train --> predict
    train --> saver
    train --> metrics
    train --> options
    predict --> options
    options --> data
    options --> networks
    data --> networks
    networks --> factory
    data --> factory
```

| module | content |
|---|---|
| `factory` | `BaseFactory`: reads a `dict[str, str]` configuration (`-mp` / `-dp` options); `parse_bool` |
| `metrics` | `Metric`: sliding-window mean of a scalar |
| `saver` | `ModelSaver`: writes `ltc_N.pt` / `ltc_N_optim.pt` every `save_every` steps and at the last step |
| `networks/liquid_cell` | `CellModel` ($f$), `LiquidCell` (fused solver, $\tau$, $A$) |
| `networks/abstract_recurent` | `AbstractLiquidRecurrent[T]`, `AbstractLiquidRecurrentFactory[T]` |
| `networks/recurrents` | task heads: `simple`, `variants`, `brain_activity`, `bfrb` |
| `networks/losses` | losses per task, reduction `sum` or `batchmean` |
| `networks/task_metrics` | `AbstractTaskMetric` accumulators: `ClassificationMetric`, `SoftClassificationMetric`, `RegressionMetric` |
| `networks/tasks` | `TaskType`, `AbstractTaskFactory` (recurrent, loss, task metric of a task type), registry `get_task_factory` |
| `networks/__init__` | `ActivationFunction`, registry `get_activation_fn`; re-exports `TaskType`, `AbstractTaskFactory`, `get_task_factory` |
| `data/abstract_dataset` | `AbstractDataset[T]`, `AbstractDatasetFactory[T]`, `PathSplitDatasetFactory[T]` |
| `data/datasets` | `household_power`, `motion_sense`, `brain_activity`, `bfrb` |
| `data/prediction_register` | `AbstractPredictionRegister`, `NoPredictionRegister` |
| `data/__init__` | `DatasetNames`, registry `get_dataset_constructor` |
| `options` | `ModelOptions`, `TrainOptions`, `EvalOptions` (pydantic): build model, loss, task metric, datasets, device |
| `train`, `predict` | training loop and evaluation loop (`Evaluation`: loss and task metrics) |

## Networks

```mermaid
classDiagram
    class CellModel {
        forward(x_t, input_t) f
    }
    class LiquidCell {
        A
        raw_tau
        forward(x_t, input_t, delta_t) x_next
    }
    class AbstractLiquidRecurrent~T~ {
        <<abstract>>
        forward(i: T, delta_t) Tensor
        #_process_input(i: T, delta_t) EncodedSequence
        #_output_processing(out) Tensor
        #_sequence_processing(outputs, delta_t) Tensor
    }
    class EncodedSequence {
        <<frozen dataclass>>
        values (batch, time, features)
        delta_t (batch, time)
        with_trailing_token(token) EncodedSequence
    }
    class LiquidRecurrent
    class LastLiquidRecurrent
    class SoftmaxLiquidRecurrent
    class SigmoidLiquidRecurrent
    class SoftplusLiquidRecurrent
    class BrainActivityLiquidRecurrent
    class BfrbLiquidRecurrent
    class BfrbFeaturesOnlyLiquidRecurrent
    LiquidCell *-- CellModel
    AbstractLiquidRecurrent *-- LiquidCell
    AbstractLiquidRecurrent ..> EncodedSequence
    AbstractLiquidRecurrent <|-- LiquidRecurrent
    LiquidRecurrent <|-- LastLiquidRecurrent
    LiquidRecurrent <|-- SoftmaxLiquidRecurrent
    LiquidRecurrent <|-- SigmoidLiquidRecurrent
    LiquidRecurrent <|-- SoftplusLiquidRecurrent
    LiquidRecurrent <|-- BrainActivityLiquidRecurrent
    AbstractLiquidRecurrent <|-- BfrbLiquidRecurrent
    AbstractLiquidRecurrent <|-- BfrbFeaturesOnlyLiquidRecurrent
```

`AbstractLiquidRecurrent.forward(i, delta_t)` encodes the input and its time steps
(`_process_input` → `EncodedSequence`: values `(batch, time, features)`, $\Delta t$ `(batch, time)`;
an encoder that resamples time resamples $\Delta t$ too, `with_trailing_token` appends a CLS step
with $\Delta t = 1$), draws $x(0)$, applies the cell once per
time step with that step's $\Delta t$, maps each state through
`_output_processing`, then reduces the list of outputs with `_sequence_processing` (stack over
time, last step, or attention pooling whose softmax weights are multiplied by $\Delta t$: padded
steps weigh 0). Encoder normalisations never mix time steps: `LayerNorm` over the channels in
`CausalConvBlock`, `GroupNorm(1, C)` on each step's grid in `BfrbLiquidRecurrent`.

Each concrete recurrent has a factory (`*LiquidRecurrentFactory`) that reads its `-mp` keys and
builds it from `neuron_number`, `unfolding_steps` and the activation.

A task type is an abstract factory of three related products: the recurrent, the loss and the task
metric. `get_task_factory(task_type)` returns its `*TaskFactory`, built from the `-mp`
configuration by `ModelOptions.get_task_factory`; each one is a `ComposedTaskFactory` given its
recurrent factory, its loss and its metric type.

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
    class BfrbTaskFactory
    class AbstractLiquidRecurrentFactory~T~ {
        <<abstract>>
        get_recurrent(neuron_number, unfolding_steps, act_fn) AbstractLiquidRecurrent~T~
    }
    BaseFactory <|-- AbstractTaskFactory
    BaseFactory <|-- AbstractLiquidRecurrentFactory
    AbstractTaskFactory <|-- ComposedTaskFactory
    ComposedTaskFactory <|-- RegressionTaskFactory
    ComposedTaskFactory <|-- BfrbTaskFactory
    ComposedTaskFactory *-- AbstractLiquidRecurrentFactory
```

Legend: `<|--` inherits, `*--` owns. One `*TaskFactory` per row of the table below (two shown).

| `TaskType` | recurrent | loss | output |
|---|---|---|---|
| `regression` | `LiquidRecurrent` | `mse_loss_time_series` | `(B, T, out)` |
| `positive_regression` | `SoftplusLiquidRecurrent` | `mse_loss_time_series` | `(B, T, out)` |
| `classification` | `LiquidRecurrent` | `cross_entropy_time_series` | `(B, T, classes)` logits |
| `multi_labels` | `SigmoidLiquidRecurrent` | `mse_loss_time_series` | `(B, T, labels)` |
| `last_classification` | `LastLiquidRecurrent` | `cross_entropy` | `(B, classes)` logits |
| `brain_activity` | `BrainActivityLiquidRecurrent` | `kl_div` | `(B, 6)` logits |
| `bfrb` | `BfrbLiquidRecurrent` | `cross_entropy` | `(B, 18)` logits |
| `bfrb_features` | `BfrbFeaturesOnlyLiquidRecurrent` | `cross_entropy` | `(B, 18)` logits |

## Data

```mermaid
classDiagram
    class BaseFactory {
        #_get_config(key, convert_fn, default)
    }
    class AbstractDatasetFactory~T~ {
        <<abstract>>
        get_train_dataset(data_path) AbstractDataset~T~
        get_held_out_dataset(data_path) AbstractDataset~T~
    }
    class PathSplitDatasetFactory~T~ {
        <<abstract>>
        get_dataset(data_path) AbstractDataset~T~
    }
    class MotionSenseDatasetFactory
    class AbstractDataset~T~ {
        <<abstract>>
        task_type TaskType
        __getitem__(index) Sample~T~
        collate_fn(samples) Batch~T~
        to_device(batch, device) Batch~T~
        #_input_to_device(data: T, device) T
        get_prediction_register() AbstractPredictionRegister
    }
    class Sample~T~ {
        input: T
        delta_t (time)
        target
    }
    class Batch~T~ {
        input: T
        delta_t (batch, time)
        target
    }
    class AbstractPredictionRegister {
        <<abstract>>
        register_batch(start_idx, prediction)
        to_file(output_folder)
    }
    BaseFactory <|-- AbstractDatasetFactory
    AbstractDatasetFactory <|-- PathSplitDatasetFactory
    AbstractDatasetFactory <|-- MotionSenseDatasetFactory
    AbstractDatasetFactory ..> AbstractDataset : builds
    AbstractDataset ..> AbstractPredictionRegister : builds
    AbstractDataset ..> Sample : builds
    AbstractDataset ..> Batch : collates
```

`Sample` / `Batch` (`data/sample.py`, frozen pydantic) carry the input, the target and
$\Delta t$, the time elapsed since the previous step in nominal sampling periods of the dataset
(first step 1; padded steps 0, so the cell leaves the state unchanged on them).
The input type `T` is a tensor, except for `bfrb`: `BfrbInput` (`networks/recurrents/bfrb.py`,
frozen dataclass of ToF `grids` and `features`, moved by `to(device)`).

| `DatasetNames` | dataset | `TaskType` | prediction export |
|---|---|---|---|
| `household_power` | `HouseholdPowerDataset` | `positive_regression` | none |
| `motion_sense` | `MotionSenseDataset` | `last_classification` | none |
| `brain_activity` | `HarmfulBrainActivityDataset` | `brain_activity` | none |
| `bfrb` | `BfrbDataset` | `bfrb` | none |
| `bfrb_features` | `BfrbFeaturesOnlyDataset` | `bfrb_features` | `sample_submission.csv` |

`train` reads `get_train_dataset` for the training set and `get_held_out_dataset` for the validation
set; `predict` reads `get_held_out_dataset`. `PathSplitDatasetFactory` (every dataset but
`motion_sense`) builds both from the path alone; `MotionSenseDatasetFactory` splits one folder by
trial. `HouseholdPowerDataset` standardizes its inputs with constants (mean and standard deviation
of the full UCI file); its target stays in kW.

The dataset's `task_type` must equal `--task-type` (asserted at start).

## Flows

```mermaid
sequenceDiagram
    participant CLI as __main__
    participant T as train_main
    participant M as AbstractLiquidRecurrent
    participant S as ModelSaver
    participant P as model_predict_on_dataset
    participant F as MLflow
    CLI->>T: ModelOptions, TrainOptions
    T->>F: start_run(run_name), log_params
    loop epoch
        loop batch (shuffle, drop_last)
            T->>M: forward(batch.input, batch.delta_t)
            T->>T: loss (batchmean), backward, clip_grad_norm 1.0, Adam step
            T->>F: loss, loss_smoothed, grad_norm (step)
            T->>S: tick_save()
            alt step % eval_every == 0 and valid set
                T->>P: valid set (no_grad, eval mode)
                P-->>T: Evaluation(loss, task)
                T->>F: valid_loss, valid_<task metric> (step)
            end
        end
    end
    T->>S: save_last()
```

`predict` seeds torch and python with `--seed`, loads `--model-path` into the model built from the same model options, runs
`model_predict_on_dataset` over the dataset, writes the prediction export of the dataset's
register into `output_folder`, and logs `eval_loss` and `eval_<task metric>` to MLflow under its
own `run_name`. Each evaluation feeds every batch to a fresh `AbstractTaskMetric` of the task
type (`AbstractTaskFactory.get_task_metric`), which accumulates its statistics and returns them in
`Evaluation.task`.
