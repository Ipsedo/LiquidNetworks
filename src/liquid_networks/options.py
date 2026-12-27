from pathlib import Path

import torch as th
from pydantic import BaseModel

from .data import AbstractDataset, DatasetNames, get_dataset_constructor
from .networks import (
    AbstractLiquidRecurrent,
    AbstractTaskFactory,
    ActivationFunction,
    TaskType,
    get_activation_fn,
    get_task_factory,
)


class ModelOptions(BaseModel):
    neuron_number: int
    unfolding_steps: int
    activation_function: ActivationFunction
    task_type: TaskType
    model_parameters: dict[str, str]
    cuda: bool

    def get_model(self) -> AbstractLiquidRecurrent:
        return self.get_task_factory().get_recurrent(
            self.neuron_number,
            self.unfolding_steps,
            get_activation_fn(self.activation_function),
        )

    def get_task_factory(self) -> AbstractTaskFactory:
        return get_task_factory(self.task_type)(self.model_parameters)

    def get_device(self) -> th.device:
        if self.cuda:
            th.backends.cudnn.benchmark = True
            return th.device("cuda")

        return th.device("cpu")


class TrainOptions(BaseModel):
    seed: int
    epoch: int
    batch_size: int
    learning_rate: float
    output_folder: str | Path
    run_name: str
    metric_window_size: int
    dataset_name: DatasetNames
    dataset_parameters: dict[str, str]
    train_dataset_path: str
    valid_dataset_path: str | None
    save_every: int
    eval_every: int
    workers: int

    def get_train_dataset(self) -> AbstractDataset:
        return get_dataset_constructor(self.dataset_name)(
            self.dataset_parameters
        ).get_train_dataset(self.train_dataset_path)

    def get_valid_dataset(self) -> AbstractDataset | None:
        if self.valid_dataset_path is None:
            return None
        return get_dataset_constructor(self.dataset_name)(
            self.dataset_parameters
        ).get_held_out_dataset(self.valid_dataset_path)


class EvalOptions(BaseModel):
    seed: int
    model_path: str
    output_folder: str
    run_name: str
    dataset_name: DatasetNames
    dataset_parameters: dict[str, str]
    dataset_path: str
    batch_size: int
    workers: int

    def get_dataset(self) -> AbstractDataset:
        return get_dataset_constructor(self.dataset_name)(
            self.dataset_parameters
        ).get_held_out_dataset(self.dataset_path)
