import json
import re
from os import listdir
from os.path import join
from typing import Callable

import pandas as pd
import torch as th
from torch import Tensor
from torch.nn import functional as th_f

from liquid_networks import networks
from liquid_networks.factory import parse_bool

from ..abstract_dataset import AbstractDataset, AbstractDatasetFactory
from ..prediction_register import AbstractPredictionRegister, NoPredictionRegister
from ..sample import Batch, Sample


def _left_pad_delta_t(delta_ts: list[th.Tensor], max_len: int) -> th.Tensor:
    return th.stack([th_f.pad(d, (max_len - d.size(0), 0)) for d in delta_ts], dim=0)


# With Grids


class BfrbDataset(AbstractDataset[networks.BfrbInput]):
    def __init__(self, data_path: str, normalize_grid: bool, normalize_features: bool) -> None:
        super().__init__(data_path)

        regex_target = re.compile(r"^(.+)_features\.pth$")

        all_files = listdir(self._data_path)
        sequence_id = []
        for f in all_files:
            match = regex_target.match(f)
            if match is not None:
                sequence_id.append(match.group(1))

        self.__idx_to_sequence_id = dict(enumerate(sequence_id))
        self.__normalize_grid = normalize_grid
        self.__normalize_features = normalize_features

    def __len__(self) -> int:
        return len(self.__idx_to_sequence_id)

    def __getitem__(self, index: int) -> Sample[networks.BfrbInput]:
        target = th.load(join(self._data_path, f"{self.__idx_to_sequence_id[index]}_target.pth"))

        grids = th.load(join(self._data_path, f"{self.__idx_to_sequence_id[index]}_grids.pth")).to(
            th.float
        )

        if self.__normalize_grid:
            grids = (grids + 1.0) / 256.0 * 2.0 - 1.0

        features = th.load(
            join(self._data_path, f"{self.__idx_to_sequence_id[index]}_features.pth")
        )

        if self.__normalize_features:
            # std normalized over time (dim=0)
            features = (features - features.mean(dim=0, keepdim=True)) / (
                features.std(dim=0, keepdim=True) + 1e-8
            )

        return Sample(
            input=networks.BfrbInput(grids, features),
            delta_t=th.ones(features.size(0)),
            target=target,
        )

    @property
    def task_type(self) -> networks.TaskType:
        return networks.TaskType.BFRB

    @property
    def collate_fn(
        self,
    ) -> Callable[[list[Sample[networks.BfrbInput]]], Batch[networks.BfrbInput]]:
        def __collate(
            samples: list[Sample[networks.BfrbInput]],
        ) -> Batch[networks.BfrbInput]:
            grids = [s.input.grids for s in samples]
            features = [s.input.features for s in samples]

            max_len = max(map(lambda g: g.size(0), grids))

            grids_tensor = th.stack(
                [th_f.pad(x, (*[0] * 6, max_len - x.size(0), 0)) for x in grids],
                dim=0,
            )

            features_tensor = th.stack(
                [th_f.pad(x, (0, 0, max_len - x.size(0), 0)) for x in features],
                dim=0,
            )

            return Batch(
                input=networks.BfrbInput(grids_tensor, features_tensor),
                delta_t=_left_pad_delta_t([s.delta_t for s in samples], max_len),
                target=th.cat([s.target for s in samples], dim=0),
            )

        return __collate

    def _input_to_device(self, data: networks.BfrbInput, device: th.device) -> networks.BfrbInput:
        return data.to(device)

    def get_prediction_register(self) -> AbstractPredictionRegister:
        return NoPredictionRegister()


class BfrbDatasetFactory(AbstractDatasetFactory[networks.BfrbInput]):
    def get_dataset(self, data_path: str) -> AbstractDataset[networks.BfrbInput]:
        return BfrbDataset(
            data_path,
            self._get_config("normalize_grid", parse_bool, True),
            self._get_config("normalize_features", parse_bool, True),
        )


# Without grids


class BfrbFeauresOnlyPredictionRegister(AbstractPredictionRegister):
    def __init__(self, get_data_id_fn: Callable[[int], str], idx_to_class: dict[int, str]) -> None:
        super().__init__(get_data_id_fn)

        self.__idx_to_class = idx_to_class

        self.__data: list[tuple[str, str]] = []

    def _register_impl(self, data_id: str, prediction: Tensor) -> None:
        self.__data.append((data_id, self.__idx_to_class[int(th.argmax(prediction).item())]))

    def to_file(self, output_folder: str) -> None:
        pd.DataFrame(self.__data, columns=["sequence_id", "gesture"]).to_csv(
            join(output_folder, "sample_submission.csv"), sep=",", index=False
        )


class BfrbFeaturesOnlyDataset(AbstractDataset[th.Tensor]):
    def __init__(self, data_path: str, normalize_features: bool) -> None:
        super().__init__(data_path)

        regex_target = re.compile(r"^(.+)_features\.pth$")

        all_files = listdir(self._data_path)
        sequence_id = []
        for f in all_files:
            match = regex_target.match(f)
            if match is not None:
                sequence_id.append(match.group(1))

        self.__idx_to_sequence_id = dict(enumerate(sequence_id))
        self.__normalize_features = normalize_features

        with open(join(self._data_path, "class_to_idx.json"), "r", encoding="utf-8") as json_file:
            self.__idx_to_class = {
                class_idx: class_name for class_name, class_idx in json.load(json_file).items()
            }

    def __len__(self) -> int:
        return len(self.__idx_to_sequence_id)

    def __getitem__(self, index: int) -> Sample[th.Tensor]:
        target = th.load(join(self._data_path, f"{self.__idx_to_sequence_id[index]}_target.pth"))

        features = th.load(
            join(self._data_path, f"{self.__idx_to_sequence_id[index]}_features.pth")
        )

        if self.__normalize_features:
            # std normalized over time (dim=0)
            features = (features - features.mean(dim=0, keepdim=True)) / (
                features.std(dim=0, keepdim=True) + 1e-8
            )

        return Sample(input=features, delta_t=th.ones(features.size(0)), target=target)

    @property
    def task_type(self) -> networks.TaskType:
        return networks.TaskType.BFRB_FEATURES

    @property
    def collate_fn(self) -> Callable[[list[Sample[th.Tensor]]], Batch[th.Tensor]]:
        def __collate(samples: list[Sample[th.Tensor]]) -> Batch[th.Tensor]:
            features = [s.input for s in samples]

            max_len = max(map(lambda f: f.size(0), features))

            features_tensor = th.stack(
                [th_f.pad(x, (0, 0, max_len - x.size(0), 0)) for x in features],
                dim=0,
            )

            return Batch(
                input=features_tensor,
                delta_t=_left_pad_delta_t([s.delta_t for s in samples], max_len),
                target=th.cat([s.target for s in samples], dim=0),
            )

        return __collate

    def _input_to_device(self, data: th.Tensor, device: th.device) -> th.Tensor:
        return data.to(device)

    def get_prediction_register(self) -> AbstractPredictionRegister:
        return BfrbFeauresOnlyPredictionRegister(
            lambda idx: self.__idx_to_sequence_id[idx],
            self.__idx_to_class,
        )


class BfrbFeaturesOnlyDatasetFactory(AbstractDatasetFactory[th.Tensor]):
    def get_dataset(self, data_path: str) -> AbstractDataset[th.Tensor]:
        return BfrbFeaturesOnlyDataset(
            data_path,
            self._get_config("normalize_features", parse_bool, True),
        )
