import json
import re
from collections.abc import Callable
from pathlib import Path
from typing import override

import pandas as pd
import torch as th
from torch import Tensor
from torch.nn import functional as th_f

from liquid_networks import networks
from liquid_networks.factory import parse_bool

from ..abstract_dataset import AbstractDataset, PathSplitDatasetFactory
from ..prediction_register import AbstractPredictionRegister, NoPredictionRegister
from ..sample import Batch, Sample


def _left_pad_delta_t(delta_ts: list[th.Tensor], max_len: int) -> th.Tensor:
    return th.stack([th_f.pad(d, (max_len - d.size(0), 0)) for d in delta_ts], dim=0)


# With Grids


def _collate_bfrb(
    samples: list[Sample[networks.BfrbInput]],
) -> Batch[networks.BfrbInput]:
    grids = [s.input.grids for s in samples]
    features = [s.input.features for s in samples]

    max_len = max(g.size(0) for g in grids)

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


class BfrbDataset(AbstractDataset[networks.BfrbInput]):
    def __init__(self, data_path: str, normalize_grid: bool, normalize_features: bool) -> None:
        super().__init__(data_path)

        regex_target = re.compile(r"^(.+)_features\.pth$")

        sequence_id = []
        for f in Path(self._data_path).iterdir():
            match = regex_target.match(f.name)
            if match is not None:
                sequence_id.append(match.group(1))

        self.__idx_to_sequence_id = dict(enumerate(sequence_id))
        self.__normalize_grid = normalize_grid
        self.__normalize_features = normalize_features

    @override
    def __len__(self) -> int:
        return len(self.__idx_to_sequence_id)

    @override
    def __getitem__(self, index: int) -> Sample[networks.BfrbInput]:
        target = th.load(Path(self._data_path) / f"{self.__idx_to_sequence_id[index]}_target.pth")

        grids = th.load(Path(self._data_path) / f"{self.__idx_to_sequence_id[index]}_grids.pth").to(
            th.float
        )

        if self.__normalize_grid:
            grids = (grids + 1.0) / 256.0 * 2.0 - 1.0

        features = th.load(
            Path(self._data_path) / f"{self.__idx_to_sequence_id[index]}_features.pth"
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
    @override
    def task_type(self) -> networks.TaskType:
        return networks.TaskType.BFRB

    @property
    @override
    def collate_fn(
        self,
    ) -> Callable[[list[Sample[networks.BfrbInput]]], Batch[networks.BfrbInput]]:
        return _collate_bfrb

    @override
    def _input_to_device(self, data: networks.BfrbInput, device: th.device) -> networks.BfrbInput:
        return data.to(device)

    @override
    def get_prediction_register(self) -> AbstractPredictionRegister:
        return NoPredictionRegister()


class BfrbDatasetFactory(PathSplitDatasetFactory[networks.BfrbInput]):
    @override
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

    @override
    def _register_impl(self, data_id: str, prediction: Tensor) -> None:
        self.__data.append((data_id, self.__idx_to_class[int(th.argmax(prediction).item())]))

    @override
    def to_file(self, output_folder: str) -> None:
        pd.DataFrame(self.__data, columns=["sequence_id", "gesture"]).to_csv(
            Path(output_folder) / "sample_submission.csv", sep=",", index=False
        )


def _collate_bfrb_features(samples: list[Sample[th.Tensor]]) -> Batch[th.Tensor]:
    features = [s.input for s in samples]

    max_len = max(f.size(0) for f in features)

    features_tensor = th.stack(
        [th_f.pad(x, (0, 0, max_len - x.size(0), 0)) for x in features],
        dim=0,
    )

    return Batch(
        input=features_tensor,
        delta_t=_left_pad_delta_t([s.delta_t for s in samples], max_len),
        target=th.cat([s.target for s in samples], dim=0),
    )


class BfrbFeaturesOnlyDataset(AbstractDataset[th.Tensor]):
    def __init__(self, data_path: str, normalize_features: bool) -> None:
        super().__init__(data_path)

        regex_target = re.compile(r"^(.+)_features\.pth$")

        sequence_id = []
        for f in Path(self._data_path).iterdir():
            match = regex_target.match(f.name)
            if match is not None:
                sequence_id.append(match.group(1))

        self.__idx_to_sequence_id = dict(enumerate(sequence_id))
        self.__normalize_features = normalize_features

        class_to_idx = json.loads(
            (Path(self._data_path) / "class_to_idx.json").read_text(encoding="utf-8")
        )
        self.__idx_to_class = {
            class_idx: class_name for class_name, class_idx in class_to_idx.items()
        }

    @override
    def __len__(self) -> int:
        return len(self.__idx_to_sequence_id)

    @override
    def __getitem__(self, index: int) -> Sample[th.Tensor]:
        target = th.load(Path(self._data_path) / f"{self.__idx_to_sequence_id[index]}_target.pth")

        features = th.load(
            Path(self._data_path) / f"{self.__idx_to_sequence_id[index]}_features.pth"
        )

        if self.__normalize_features:
            # std normalized over time (dim=0)
            features = (features - features.mean(dim=0, keepdim=True)) / (
                features.std(dim=0, keepdim=True) + 1e-8
            )

        return Sample(input=features, delta_t=th.ones(features.size(0)), target=target)

    @property
    @override
    def task_type(self) -> networks.TaskType:
        return networks.TaskType.BFRB_FEATURES

    @property
    @override
    def collate_fn(self) -> Callable[[list[Sample[th.Tensor]]], Batch[th.Tensor]]:
        return _collate_bfrb_features

    @override
    def _input_to_device(self, data: th.Tensor, device: th.device) -> th.Tensor:
        return data.to(device)

    @override
    def get_prediction_register(self) -> AbstractPredictionRegister:
        return BfrbFeauresOnlyPredictionRegister(
            lambda idx: self.__idx_to_sequence_id[idx],
            self.__idx_to_class,
        )


class BfrbFeaturesOnlyDatasetFactory(PathSplitDatasetFactory[th.Tensor]):
    @override
    def get_dataset(self, data_path: str) -> AbstractDataset[th.Tensor]:
        return BfrbFeaturesOnlyDataset(
            data_path,
            self._get_config("normalize_features", parse_bool, True),
        )
