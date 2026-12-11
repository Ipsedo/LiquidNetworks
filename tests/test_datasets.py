import json
from pathlib import Path

import pytest
import torch as th

from liquid_networks import networks
from liquid_networks.data import AbstractDataset, Sample
from liquid_networks.data.datasets.bfrb import BfrbFeaturesOnlyDataset
from liquid_networks.data.datasets.household_power import HouseholdPowerDataset
from liquid_networks.data.prediction_register import (
    AbstractPredictionRegister,
    NoPredictionRegister,
)


class _RegularDataset(AbstractDataset[th.Tensor]):
    def __init__(self, length: int, time_steps: int) -> None:
        super().__init__("")
        self.__length = length
        self.__time_steps = time_steps

    def __len__(self) -> int:
        return self.__length

    def __getitem__(self, index: int) -> Sample[th.Tensor]:
        return Sample(
            input=th.randn(self.__time_steps, 3),
            delta_t=th.ones(self.__time_steps),
            target=th.tensor(index),
        )

    @property
    def task_type(self) -> networks.TaskType:
        return networks.TaskType.LAST_CLASSIFICATION

    def _input_to_device(self, data: th.Tensor, device: th.device) -> th.Tensor:
        return data.to(device)

    def get_prediction_register(self) -> AbstractPredictionRegister:
        return NoPredictionRegister()


@pytest.mark.parametrize("batch_size", [1, 3])
@pytest.mark.parametrize("time_steps", [2, 5])
def test_default_collate(batch_size: int, time_steps: int) -> None:
    dataset = _RegularDataset(batch_size, time_steps)

    batch = dataset.to_device(
        dataset.collate_fn([dataset[i] for i in range(batch_size)]), th.device("cpu")
    )

    assert batch.input.size() == (batch_size, time_steps, 3)
    assert batch.delta_t.size() == (batch_size, time_steps)
    assert batch.target.size() == (batch_size,)


@pytest.mark.parametrize("lengths", [[3, 5], [4, 4, 2]])
def test_bfrb_features_collate_pads_delta_t_with_zero(tmp_path: Path, lengths: list[int]) -> None:
    for idx, length in enumerate(lengths):
        th.save(th.randn(length, 12), tmp_path / f"s{idx}_features.pth")
        th.save(th.tensor([0]), tmp_path / f"s{idx}_target.pth")
    (tmp_path / "class_to_idx.json").write_text(json.dumps({"a": 0}), encoding="utf-8")

    dataset = BfrbFeaturesOnlyDataset(str(tmp_path), True)
    batch = dataset.collate_fn([dataset[i] for i in range(len(dataset))])

    max_len = max(lengths)
    for row, sample in zip(batch.delta_t, (dataset[i] for i in range(len(dataset)))):
        nb_pad = max_len - sample.delta_t.size(0)
        assert th.equal(row[:nb_pad], th.zeros(nb_pad))
        assert th.equal(row[nb_pad:], th.ones(max_len - nb_pad))


@pytest.mark.parametrize("gap_minutes", [2, 5])
def test_household_power_delta_t_from_timestamps(tmp_path: Path, gap_minutes: int) -> None:
    header = (
        "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;"
        "Sub_metering_1;Sub_metering_2;Sub_metering_3"
    )
    minutes = [0, 1, 1 + gap_minutes, 2 + gap_minutes, 3 + gap_minutes]
    rows = [f"16/12/2006;17:{m:02d}:00;1.0;0.1;234.0;4.0;0.0;1.0;17.0" for m in minutes]
    rows.insert(2, "16/12/2006;17:59:00;?;?;?;?;?;?;?")
    csv_path = tmp_path / "power.txt"
    csv_path.write_text("\n".join([header, *rows]), encoding="utf-8")

    sample = HouseholdPowerDataset(str(csv_path), 3)[0]

    assert th.equal(sample.delta_t, th.tensor([1.0, 1.0, float(gap_minutes)]))
