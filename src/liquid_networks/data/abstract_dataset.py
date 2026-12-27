from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import override

import torch as th
from torch.utils.data import Dataset, default_collate

from liquid_networks import networks
from liquid_networks.factory import BaseFactory

from .prediction_register import AbstractPredictionRegister
from .sample import Batch, Sample


def _stack_samples[T](samples: list[Sample[T]]) -> Batch[T]:
    return Batch(
        input=default_collate([s.input for s in samples]),
        delta_t=th.stack([s.delta_t for s in samples]),
        target=th.stack([s.target for s in samples]),
    )


class AbstractDataset[T](ABC, Dataset):
    def __init__(self, data_path: str) -> None:
        super().__init__()

        self._data_path = data_path

    @abstractmethod
    def __len__(self) -> int:
        pass

    @abstractmethod
    @override
    def __getitem__(self, index: int) -> Sample[T]:
        pass

    @property
    @abstractmethod
    def task_type(self) -> networks.TaskType:
        pass

    def __str__(self) -> str:
        return f"{self.__class__.__name__}(data_path={self._data_path})"

    def __repr__(self) -> str:
        return str(self)

    @property
    def collate_fn(self) -> Callable[[list[Sample[T]]], Batch[T]]:
        return _stack_samples

    def to_device(self, batch: Batch[T], device: th.device) -> Batch[T]:
        return Batch(
            input=self._input_to_device(batch.input, device),
            delta_t=batch.delta_t.to(device),
            target=batch.target.to(device),
        )

    @abstractmethod
    def _input_to_device(self, data: T, device: th.device) -> T:
        pass

    @abstractmethod
    def get_prediction_register(self) -> AbstractPredictionRegister:
        pass


class AbstractDatasetFactory[T](BaseFactory, ABC):
    @abstractmethod
    def get_train_dataset(self, data_path: str) -> AbstractDataset[T]:
        pass

    @abstractmethod
    def get_held_out_dataset(self, data_path: str) -> AbstractDataset[T]:
        pass


# train and held-out data live under two paths
class PathSplitDatasetFactory[T](AbstractDatasetFactory[T], ABC):
    @abstractmethod
    def get_dataset(self, data_path: str) -> AbstractDataset[T]:
        pass

    @override
    def get_train_dataset(self, data_path: str) -> AbstractDataset[T]:
        return self.get_dataset(data_path)

    @override
    def get_held_out_dataset(self, data_path: str) -> AbstractDataset[T]:
        return self.get_dataset(data_path)
