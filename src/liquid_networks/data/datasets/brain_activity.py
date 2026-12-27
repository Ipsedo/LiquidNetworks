import re
from pathlib import Path
from typing import override

import torch as th
from tqdm import tqdm

from liquid_networks import networks
from liquid_networks.factory import parse_bool

from ..abstract_dataset import AbstractDataset, PathSplitDatasetFactory
from ..prediction_register import AbstractPredictionRegister, NoPredictionRegister
from ..sample import Sample


class HarmfulBrainActivityDataset(AbstractDataset[th.Tensor]):
    def __init__(self, data_path: str, normalize: bool) -> None:
        super().__init__(data_path)

        folder = Path(data_path)

        assert folder.is_dir()

        re_file = re.compile(r"^\d+_eeg\.pt$")

        self.__index_list = [
            f.name.split("_")[0]
            for f in tqdm(list(folder.iterdir()))
            if f.is_file() and re_file.match(f.name)
        ]

        self.__normalize = normalize

    @override
    def __len__(self) -> int:
        return len(self.__index_list)

    @override
    def __getitem__(self, index: int) -> Sample[th.Tensor]:
        file_index = self.__index_list[index]

        features = th.abs(th.load(Path(self._data_path) / f"{file_index}_eeg.pt"))

        if self.__normalize:
            # normalize over time (dim=0)
            features = (features - th.mean(features, dim=0, keepdim=True)) / (
                th.std(features, dim=0, keepdim=True) + 1e-8
            )

        return Sample(
            input=features,
            delta_t=th.ones(features.size(0)),
            target=th.load(Path(self._data_path) / f"{file_index}_classes.pt"),
        )

    @property
    @override
    def task_type(self) -> networks.TaskType:
        return networks.TaskType.BRAIN_ACTIVITY

    @override
    def _input_to_device(self, data: th.Tensor, device: th.device) -> th.Tensor:
        return data.to(device)

    @override
    def get_prediction_register(self) -> AbstractPredictionRegister:
        return NoPredictionRegister()


class HarmfulBrainActivityDatasetFactory(PathSplitDatasetFactory[th.Tensor]):
    @override
    def get_dataset(self, data_path: str) -> AbstractDataset[th.Tensor]:
        return HarmfulBrainActivityDataset(
            data_path, self._get_config("normalize", parse_bool, False)
        )
