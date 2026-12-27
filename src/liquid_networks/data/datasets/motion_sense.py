import re
from pathlib import Path
from typing import Final, override

import pandas as pd
import torch as th

from liquid_networks import networks

from ..abstract_dataset import AbstractDataset, AbstractDatasetFactory
from ..prediction_register import AbstractPredictionRegister, NoPredictionRegister
from ..sample import Sample

_TRAIN_TRIALS: Final[range] = range(1, 10)
_HELD_OUT_TRIALS: Final[range] = range(10, 17)


# MotionSense Dataset: Sensor Based Human Activity and Attribute Recognition
class MotionSenseDataset(AbstractDataset[th.Tensor]):
    def __init__(self, dataset_path: str, trials: range, sequence_length: int) -> None:
        # pylint: disable=too-many-locals
        super().__init__(dataset_path)

        self.__seq_length = sequence_length

        regex_activity = re.compile(r"^(\w+)_(\d+)$")
        regex_subject = re.compile(r"^sub_(\d+)\.csv$")

        data_path = Path(dataset_path) / "A_DeviceMotion_data" / "A_DeviceMotion_data"

        df_list: list[pd.DataFrame] = []

        for d in data_path.iterdir():
            matched_dir = regex_activity.match(d.name)
            if d.is_dir() and matched_dir:
                act = matched_dir.group(1)
                trial = matched_dir.group(2)

                for f in d.iterdir():
                    matched_file = regex_subject.match(f.name)
                    if f.is_file() and matched_file:
                        subject = matched_file.group(1)

                        sub_df = pd.read_csv(f, sep=",")
                        sub_df["act"] = act
                        sub_df["trial"] = int(trial)
                        sub_df["subject"] = int(subject)
                        sub_df["file_index"] = len(df_list)
                        sub_df = sub_df.iloc[len(sub_df) % self.__seq_length :, :]
                        sub_df["time"] = list(range(len(sub_df)))

                        df_list.append(sub_df)

        self.__df = pd.concat(df_list).drop("Unnamed: 0", axis=1)

        self.__df = self.__df[self.__df["trial"].isin(trials)]

        self.__features_columns = [
            "attitude.roll",
            "attitude.pitch",
            "attitude.yaw",
            "gravity.x",
            "gravity.y",
            "gravity.z",
            "rotationRate.x",
            "rotationRate.y",
            "rotationRate.z",
            "userAcceleration.x",
            "userAcceleration.y",
            "userAcceleration.z",
        ]
        self.__target_column = "act"

        self.__class_to_idx = {
            c: i for i, c in enumerate(sorted(self.__df[self.__target_column].unique()))
        }

    @override
    def __len__(self) -> int:
        return len(self.__df) // self.__seq_length

    @override
    def __getitem__(self, index: int) -> Sample[th.Tensor]:
        index_start = index * self.__seq_length
        index_end = (index + 1) * self.__seq_length

        sub_df = self.__df.iloc[index_start:index_end]

        features_df = sub_df[self.__features_columns].astype(float).fillna(0)
        target_variable = self.__class_to_idx[sub_df[self.__target_column].iloc[0]]

        return Sample(
            input=th.tensor(features_df.to_numpy(), dtype=th.float),
            delta_t=th.ones(len(features_df)),
            target=th.tensor(target_variable, dtype=th.long),
        )

    @property
    @override
    def task_type(self) -> networks.TaskType:
        return networks.TaskType.LAST_CLASSIFICATION

    @override
    def _input_to_device(self, data: th.Tensor, device: th.device) -> th.Tensor:
        return data.to(device)

    @override
    def get_prediction_register(self) -> AbstractPredictionRegister:
        return NoPredictionRegister()


class MotionSenseDatasetFactory(AbstractDatasetFactory[th.Tensor]):
    def __get_trials(self, data_path: str, trials: range) -> AbstractDataset[th.Tensor]:
        return MotionSenseDataset(data_path, trials, self._get_config("sequence_length", int, 32))

    @override
    def get_train_dataset(self, data_path: str) -> AbstractDataset[th.Tensor]:
        return self.__get_trials(data_path, _TRAIN_TRIALS)

    @override
    def get_held_out_dataset(self, data_path: str) -> AbstractDataset[th.Tensor]:
        return self.__get_trials(data_path, _HELD_OUT_TRIALS)
