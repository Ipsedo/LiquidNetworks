# LiquidNetworks

My python template for liquid_networks.

## Installation

```bash
cd /path/to/LiquidNetworks
# install uv venv
uv sync
```

## Usage

```shell
# to print CLI help
uv run python -m liquid_networks --help
```

Every option, dataset layout and logged metric: [docs/USAGE.md](docs/USAGE.md).
Code structure and flows: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

## Datasets

Three datasets can be loaded :
- [Household Power](https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption)
- Motion Sens
- [Harmfull Brain Activity](https://www.kaggle.com/competitions/hms-harmful-brain-activity-classification)

Feel free to propose a pull request if you want to add new datasets!
