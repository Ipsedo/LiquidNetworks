from typing import Final, override

import pandas as pd
import torch as th

from liquid_networks import networks

from ..abstract_dataset import AbstractDataset, PathSplitDatasetFactory
from ..prediction_register import AbstractPredictionRegister, NoPredictionRegister
from ..sample import Sample

_SAMPLING_PERIOD: Final[pd.Timedelta] = pd.Timedelta(minutes=1)

# (mean, std) per input column over the full UCI file
_INPUT_STATISTICS: Final[dict[str, tuple[float, float]]] = {
    "Global_reactive_power": (0.123714, 0.112722),
    "Voltage": (240.839858, 3.239986),
    "Global_intensity": (4.627759, 4.444395),
    "Sub_metering_1": (1.121923, 6.153030),
    "Sub_metering_2": (1.298520, 5.822025),
    "Sub_metering_3": (6.458447, 8.437152),
}


# https://archive.ics.uci.edu/dataset/235/individual+household+electric+power+consumption
class HouseholdPowerDataset(AbstractDataset[th.Tensor]):
    def __init__(self, csv_path: str, sequence_length: int) -> None:
        # pylint: disable=too-many-locals
        super().__init__(csv_path)

        self.__seq_length = sequence_length

        self.__df = pd.read_csv(csv_path, sep=";", header=0, low_memory=False)
        self.__df["timestamp"] = pd.to_datetime(
            self.__df["Date"] + " " + self.__df["Time"], format="%d/%m/%Y %H:%M:%S"
        )
        self.__df = self.__df.drop(columns=["Date", "Time"])

        self.__target_variable = "Global_active_power"
        self.__features_column = list(_INPUT_STATISTICS)

        self.__df = self.__df[self.__df[self.__target_variable] != "?"]

        self.__df[self.__target_variable] = (
            self.__df[self.__target_variable].astype(float).fillna(0.0)
        )
        for c, (mean, std) in _INPUT_STATISTICS.items():
            self.__df[c] = (self.__df[c].astype(float).fillna(0.0) - mean) / std

        # an item spans sequence_length + 1 rows
        self.__df = self.__df.iloc[(len(self.__df) - 1) % self.__seq_length :, :]

    @override
    def __len__(self) -> int:
        return (len(self.__df) - 1) // self.__seq_length

    @override
    def __getitem__(self, index: int) -> Sample[th.Tensor]:
        index_start = index * self.__seq_length
        index_end = (index + 1) * self.__seq_length

        sub_df = self.__df.iloc[index_start : index_end + 1, :]

        features_df = sub_df[self.__features_column].iloc[:-1, :]
        target_variable = sub_df[[self.__target_variable]].iloc[1:, :]
        delta_t = (sub_df["timestamp"].iloc[:-1].diff() / _SAMPLING_PERIOD).fillna(1.0)

        return Sample(
            input=th.tensor(features_df.to_numpy(), dtype=th.float),
            delta_t=th.tensor(delta_t.to_numpy(), dtype=th.float),
            target=th.tensor(target_variable.to_numpy(), dtype=th.float),
        )

    @property
    @override
    def task_type(self) -> networks.TaskType:
        return networks.TaskType.POSITIVE_REGRESSION

    @override
    def _input_to_device(self, data: th.Tensor, device: th.device) -> th.Tensor:
        return data.to(device)

    @override
    def get_prediction_register(self) -> AbstractPredictionRegister:
        return NoPredictionRegister()


class HouseholdPowerDatasetFactory(PathSplitDatasetFactory[th.Tensor]):
    @override
    def get_dataset(self, data_path: str) -> AbstractDataset[th.Tensor]:
        return HouseholdPowerDataset(data_path, self._get_config("sequence_length", int, 256))
