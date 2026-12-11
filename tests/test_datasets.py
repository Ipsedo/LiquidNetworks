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


def _write_household_csv(path: Path, minutes: list[int], missing_rows: list[int]) -> None:
    header = (
        "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;"
        "Sub_metering_1;Sub_metering_2;Sub_metering_3"
    )
    rows = [
        f"16/12/2006;{m // 60:02d}:{m % 60:02d}:00;"
        + ";".join(["?" if r in missing_rows else "1.0"] * 7)
        for r, m in enumerate(minutes)
    ]
    path.write_text("\n".join([header, *rows]), encoding="utf-8")


@pytest.mark.parametrize("gap_minutes", [2, 5])
def test_household_power_delta_t_from_timestamps(tmp_path: Path, gap_minutes: int) -> None:
    minutes = [0, 1, 2, 2 + gap_minutes, 3 + gap_minutes]
    _write_household_csv(tmp_path / "power.txt", minutes, [])

    sample = HouseholdPowerDataset(str(tmp_path / "power.txt"), 4)[0]

    assert th.equal(sample.delta_t, th.tensor([1.0, 1.0, 1.0, float(gap_minutes)]))


@pytest.mark.parametrize("nb_rows", [9, 10, 13])
@pytest.mark.parametrize("missing_rows", [[], [0], [2, 7]])
@pytest.mark.parametrize("sequence_length", [3, 4])
def test_household_power_items_have_full_length(
    tmp_path: Path, nb_rows: int, missing_rows: list[int], sequence_length: int
) -> None:
    _write_household_csv(tmp_path / "power.txt", list(range(nb_rows)), missing_rows)

    dataset = HouseholdPowerDataset(str(tmp_path / "power.txt"), sequence_length)

    assert len(dataset) == (nb_rows - len(missing_rows) - 1) // sequence_length
    for sample in [dataset[index] for index in range(len(dataset))]:
        assert sample.input.size() == (sequence_length, 6)
        assert sample.delta_t.size() == (sequence_length,)
        assert sample.target.size() == (sequence_length, 1)
