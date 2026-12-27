# LiquidNetworks

[![CI](https://github.com/Ipsedo/LiquidNetworks/actions/workflows/ci.yml/badge.svg)](https://github.com/Ipsedo/LiquidNetworks/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.14-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
[![uv](https://img.shields.io/badge/packaging-uv-de5fe9)](https://docs.astral.sh/uv/)
[![MLflow](https://img.shields.io/badge/tracking-MLflow-0194e2)](https://mlflow.org/)

PyTorch implementation of **Liquid Time-Constant networks** (Hasani et al., AAAI 2021), with
task-specific heads, a `train` / `predict` command-line interface and MLflow experiment tracking.

## Model

Each neuron state $x(t) \in \mathbb{R}^N$ follows an ODE whose time constant depends on the input
$I(t)$ through a learned network $f$:

$$\frac{dx(t)}{dt} = -\Big[\frac{1}{\tau} + f\big(x(t), I(t), \theta\big)\Big] \odot x(t) + f\big(x(t), I(t), \theta\big) \odot A$$

It is integrated with the paper's **fused solver**, unfolded $L$ times per input sample over the
time $\Delta t$ elapsed since the previous sample, given by the dataset:

$$x(t+\Delta t) = \frac{x(t) + \Delta t\, f \odot A}{1 + \Delta t\,\big(1/\tau + f\big)}$$

$\tau > 0$ (time constants), $A$ (bias vector) and $\theta$ are learned by backpropagation through
time.

## Features

- Fused-solver LTC cell with configurable state size $N$, unfolding steps $L$ and activation
  function; per-step $\Delta t$ from the data (irregular sampling supported).
- Task heads: regression, positive regression, classification (per step or last step),
  multi-label, and dataset-specific heads (EEG brain activity, BFRB sensor data).
- Losses and task metrics per task type (accuracy, macro-F1, per-class recall, KL divergence,
  MSE / MAE / R²), logged during validation and prediction.
- MLflow tracking of losses, gradient norm and task metrics; periodic checkpoints.
- Fully typed code base (mypy strict defs), pylint, pytest and pre-commit, checked in CI.

## Installation

Requires Python ≥ 3.14.

From [PyPI](https://pypi.org/project/liquid-networks/), with pip:

```bash
pip install liquid-networks
```

or with [uv](https://docs.astral.sh/uv/), as a project dependency or as a standalone CLI:

```bash
uv add liquid-networks
uv tool install liquid-networks
```

From source:

```bash
git clone https://github.com/Ipsedo/LiquidNetworks.git
cd LiquidNetworks
uv sync
```

The commands below run from a source checkout (`uv run liquidnetworks …`); once installed from
PyPI, call `liquidnetworks …` directly.

## Quick start

### Python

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

### Command line

Point MLflow to a tracking server:

```bash
export MLFLOW_TRACKING_URI=http://<host>:<port>
```

Train on MotionSense (model options come before the mode):

```bash
uv run liquidnetworks --task-type last_classification --activation-function sigmoid \
    -mp input_size=12 -mp output_size=6 \
    train motion_sense_ltc32 ./out/motion_sense_ltc32 \
    --dataset motion_sense --train-dataset-path /data/motion_sense
```

Evaluate a checkpoint with the same model options:

```bash
uv run liquidnetworks --task-type last_classification --activation-function sigmoid \
    -mp input_size=12 -mp output_size=6 \
    predict motion_sense_eval ./out/motion_sense_eval \
    --model-path ./out/motion_sense_ltc32/ltc_1024.pt \
    --dataset motion_sense --dataset-path /data/motion_sense
```

Full CLI help:

```bash
uv run liquidnetworks --help
```

## Datasets

| `--dataset` | task | source |
|---|---|---|
| `household_power` | positive regression | [UCI Individual Household Electric Power Consumption](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption) |
| `motion_sense` | sequence classification | [MotionSense](https://github.com/mmalekzadeh/motion-sense) |
| `brain_activity` | soft-label EEG classification | [Kaggle HMS — Harmful Brain Activity Classification](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification) |
| `bfrb`, `bfrb_features` | gesture classification | [Kaggle CMI — Detect Behavior with Sensor Data](https://www.kaggle.com/competitions/cmi-detect-behavior-with-sensor-data) |

The notebooks in [`notebooks/`](https://github.com/Ipsedo/LiquidNetworks/tree/master/notebooks) prepare the brain activity and BFRB folders
(`uv sync --group notebooks`). Expected
layouts and per-dataset parameters are listed in [`docs/USAGE.md`](https://github.com/Ipsedo/LiquidNetworks/blob/master/docs/USAGE.md).

## Documentation

| document | content |
|---|---|
| [`docs/USAGE.md`](https://github.com/Ipsedo/LiquidNetworks/blob/master/docs/USAGE.md) | every CLI option and default, model / dataset parameters, data layouts, logged metrics |
| [`docs/ARCHITECTURE.md`](https://github.com/Ipsedo/LiquidNetworks/blob/master/docs/ARCHITECTURE.md) | module graph, class diagrams, training and prediction flows |

## Development

```bash
uv sync
uv run pre-commit install
uv run pre-commit run --all-files   # black, isort, pycln, mypy, pylint, pytest
```

Contributions are welcome — new datasets and task heads in particular. Please open a pull request
with a shape test for any new network or dataset.

## Reference

```bibtex
@inproceedings{hasani2021liquid,
  title     = {Liquid Time-constant Networks},
  author    = {Hasani, Ramin and Lechner, Mathias and Amini, Alexander and Rus, Daniela and Grosu, Radu},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  volume    = {35},
  number    = {9},
  pages     = {7657--7665},
  year      = {2021}
}
```
