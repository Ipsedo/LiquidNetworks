# Usage

## Install

From PyPI:

```shell
pip install liquid-networks
uv add liquid-networks
uv tool install liquid-networks
```

From source:

```shell
uv sync
```

## Python API

A task head is a plain `nn.Module`; train and infer it with your own loop:

```python
import torch as th
from torch.nn import functional as th_f

from liquid_networks.networks.recurrents.simple import LiquidRecurrent

model = LiquidRecurrent(
    neuron_number=32,
    input_size=3,
    unfolding_steps=6,
    activation_function=th.tanh,
    output_size=1,
)
optim = th.optim.Adam(model.parameters(), lr=1e-2)

x = th.randn(16, 50, 3)  # (batch, time, input_size)
y = x.sum(dim=2, keepdim=True)  # (batch, time, output_size)
delta_t = th.ones(16, 50)  # (batch, time)

# train
for _ in range(100):
    loss = th_f.mse_loss(model(x, delta_t), y)
    optim.zero_grad()
    loss.backward()
    optim.step()

# inference
model.eval()
with th.no_grad():
    pred = model(x, delta_t)  # (batch, time, output_size)
```

## Tracking

Runs are logged to MLflow; point the client to the server before `train` or `predict`:

```shell
export MLFLOW_TRACKING_URI=http://<host>:<port>
```

## Train

```shell
uv run liquidnetworks [model options] --task-type <task> --activation-function <fn> \
    train <run_name> <output_folder> --dataset <dataset> --train-dataset-path <path> [train options]
```

Model options come before the mode. Example (MotionSense):

```shell
uv run liquidnetworks --task-type last_classification --activation-function sigmoid \
    -mp input_size=12 -mp output_size=6 \
    train motion_sense_ltc32 ./out/motion_sense_ltc32 \
    --dataset motion_sense --train-dataset-path /data/motion_sense
```

## Predict

```shell
uv run liquidnetworks [model options] predict <run_name> <output_folder> \
    --model-path <output_folder_of_train>/ltc_N.pt --dataset <dataset> --dataset-path <path>
```

The model options must be those of the training run.

## Model options

| option | default | description |
|---|---|---|
| `--seed` | `314159` | torch and python seed (`train` and `predict`) |
| `--neuron-number` | `32` | LTC state size $N$ |
| `--unfolding-steps` | `6` | solver sub-steps $L$ per input sample |
| `--task-type` | required | `regression`, `positive_regression`, `classification`, `multi_labels`, `last_classification`, `brain_activity`, `bfrb`, `bfrb_features` |
| `--activation-function` | required | `mish`, `tanh`, `sigmoid`, `relu`, `gelu`, `leaky_relu`, `hard_tanh` |
| `-mp`, `--model-parameters` | `[]` | repeated `key=value`, keys per task below |
| `--cuda` | off | run on CUDA |

## Train options

| option | default | description |
|---|---|---|
| `run_name` | required | MLflow run name |
| `output_folder` | required | checkpoints `ltc_N.pt`, `ltc_N_optim.pt` |
| `--epoch` | `200` | epochs |
| `--batch-size` | `128` | batch size (`drop_last`) |
| `--learning-rate` | `1e-2` | Adam learning rate |
| `--metric-window-size` | `64` | window of `loss_smoothed` |
| `--dataset` | required | `household_power`, `motion_sense`, `brain_activity`, `bfrb`, `bfrb_features` |
| `-dp`, `--dataset-parameters` | `[]` | repeated `key=value`, keys per dataset below; applied to the train and the valid set |
| `--train-dataset-path` | required | training data |
| `--valid-dataset-path` | none | validation data; enables `valid_loss` |
| `--save-every` | `1024` | checkpoint period, in steps; the last step is always saved |
| `--eval-every` | `1024` | validation period, in steps |
| `--dataloader-workers` | `4` | DataLoader workers |

## Predict options

| option | default | description |
|---|---|---|
| `run_name` | required | MLflow run name |
| `output_folder` | required | prediction export |
| `--model-path` | required | checkpoint `ltc_N.pt` |
| `--dataset` | required | as for `train` |
| `-dp`, `--dataset-parameters` | `[]` | as for `train` |
| `--dataset-path` | required | data to evaluate |
| `--batch-size` | `256` | batch size |
| `--dataloader-workers` | `4` | DataLoader workers |

## Model parameters (`-mp`) per task

| `--task-type` | keys |
|---|---|
| `regression`, `positive_regression`, `classification`, `multi_labels`, `last_classification` | `input_size` (int), `output_size` (int) |
| `brain_activity` | `input_size` (int), `nb_layers` (int), `factor` (float) |
| `bfrb`, `bfrb_features` | `dropout` (float) |

## Dataset parameters (`-dp`) and data layout

| `--dataset` | task | keys (default) | path |
|---|---|---|---|
| `household_power` | `positive_regression` | `sequence_length` (256) | the UCI CSV file (`;`-separated); inputs standardized with constants of the full file, target in kW |
| `motion_sense` | `last_classification` | `sequence_length` (32) | folder containing `A_DeviceMotion_data/A_DeviceMotion_data/`; training set: trials 1–9, validation set and `predict`: trials 10–16, same path for both |
| `brain_activity` | `brain_activity` | `normalize` (False) | folder of `<id>_eeg.pt`, `<id>_classes.pt` |
| `bfrb` | `bfrb` | `normalize_grid` (True), `normalize_features` (True) | folder of `<id>_features.pth`, `<id>_grids.pth`, `<id>_target.pth` |
| `bfrb_features` | `bfrb_features` | `normalize_features` (True) | folder of `<id>_features.pth`, `<id>_target.pth`, `class_to_idx.json` |

$\Delta t$ (time elapsed between two input samples, in nominal sampling periods) comes from the
data: `household_power` computes it from `Date`/`Time` (1-minute period, a gap of $k$ minutes
gives $k$); the other datasets have no timestamps and use $1$.

Boolean keys accept `true` or `false` (case-insensitive); any other value, empty included, is an error.

Notebooks in `notebooks/` prepare the brain activity and BFRB folders; their dependencies:

```shell
uv sync --group notebooks
```

## Logged metrics

| metric | mode | description |
|---|---|---|
| `loss` | train | last batch loss |
| `loss_smoothed` | train | mean over `--metric-window-size` batches |
| `grad_norm` | train | mean per-parameter gradient norm after clipping (total norm 1) |
| `valid_loss` | train | mean loss per example on the valid set |
| `eval_loss` | predict | mean loss per example on the evaluated set |
| `valid_<name>` | train | task metric `<name>` on the valid set, at the steps of `valid_loss` |
| `eval_<name>` | predict | task metric `<name>` on the evaluated set |

Task metrics `<name>` per task type, over every example (every time step for `(B, T, C)`
outputs):

| task type | `<name>` |
|---|---|
| `classification`, `last_classification`, `bfrb`, `bfrb_features` | `accuracy`, `macro_f1`, `recall_<i>` per class index `i` present in the targets |
| `brain_activity` | `kl_div` (mean $KL(q \| \mathrm{softmax}(z))$ per example), `accuracy` ($\arg\max$ against $\arg\max q$) |
| `regression`, `positive_regression`, `multi_labels` | `mse`, `mae`, `r2` over every target element, target units |

## Checks

```shell
uv run pre-commit run --all-files
```
