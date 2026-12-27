import json
from pathlib import Path

import pytest
import torch as th
from torch.utils.data import DataLoader

from liquid_networks import networks
from liquid_networks.data import AbstractDataset, Sample
from liquid_networks.data.datasets.bfrb import BfrbDataset, BfrbFeaturesOnlyDataset
from liquid_networks.data.datasets.household_power import HouseholdPowerDataset
from liquid_networks.data.datasets.motion_sense import MotionSenseDatasetFactory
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


def test_household_power_standardizes_inputs_only(tmp_path: Path) -> None:
    header = (
        "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;"
        "Sub_metering_1;Sub_metering_2;Sub_metering_3"
    )
    means = "0.123714;240.839858;4.627759;1.121923;1.298520;6.458447"
    one_std_above = "0.236436;244.079844;9.072154;7.274953;7.120545;14.895599"
    rows = [
        f"16/12/2006;00:00:00;1.5;{means}",
        f"16/12/2006;00:01:00;2.5;{one_std_above}",
        f"16/12/2006;00:02:00;3.5;{means}",
    ]
    (tmp_path / "power.txt").write_text("\n".join([header, *rows]), encoding="utf-8")

    sample = HouseholdPowerDataset(str(tmp_path / "power.txt"), 2)[0]

    assert th.allclose(sample.input, th.tensor([[0.0], [1.0]]).expand(2, 6), atol=1e-5)
    assert th.equal(sample.target, th.tensor([[2.5], [3.5]]))


def _write_bfrb_folder(path: Path, lengths: list[int]) -> None:
    for idx, length in enumerate(lengths):
        th.save(th.randn(length, 12), path / f"s{idx}_features.pth")
        th.save(th.zeros(length, 5, 8, 8, dtype=th.uint8), path / f"s{idx}_grids.pth")
        th.save(th.tensor([0]), path / f"s{idx}_target.pth")
    (path / "class_to_idx.json").write_text(json.dumps({"a": 0}), encoding="utf-8")


@pytest.mark.parametrize("with_grids", [True, False])
def test_bfrb_collate_runs_in_workers(tmp_path: Path, with_grids: bool) -> None:
    _write_bfrb_folder(tmp_path, [3, 5, 2, 4])
    dataset: AbstractDataset = (
        BfrbDataset(str(tmp_path), True, True)
        if with_grids
        else BfrbFeaturesOnlyDataset(str(tmp_path), True)
    )

    loader = DataLoader(dataset, batch_size=2, num_workers=2, collate_fn=dataset.collate_fn)

    assert sum(batch.target.size(0) for batch in loader) == 4


def test_motion_sense_train_and_held_out_trials_are_disjoint(tmp_path: Path) -> None:
    columns = [
        *(f"attitude.{a}" for a in ("roll", "pitch", "yaw")),
        *(f"{s}.{a}" for s in ("gravity", "rotationRate", "userAcceleration") for a in "xyz"),
    ]
    for trial in (1, 9, 11, 16):
        folder = tmp_path / "A_DeviceMotion_data" / "A_DeviceMotion_data" / f"wlk_{trial}"
        folder.mkdir(parents=True)
        lines = [",".join(["", *columns])] + [f"{i}," + ",".join([str(trial)] * 12) for i in (0, 1)]
        (folder / "sub_1.csv").write_text("\n".join(lines), encoding="utf-8")

    factory = MotionSenseDatasetFactory({"sequence_length": "2"})
    train = factory.get_train_dataset(str(tmp_path))
    held_out = factory.get_held_out_dataset(str(tmp_path))

    # every input value is its trial number
    assert {int(train[i].input[0, 0]) for i in range(len(train))} == {1, 9}
    assert {int(held_out[i].input[0, 0]) for i in range(len(held_out))} == {11, 16}
