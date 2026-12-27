from collections.abc import Callable
from enum import StrEnum
from typing import Final

import torch as th
from torch.nn import functional as th_f

from .abstract_recurent import AbstractLiquidRecurrent
from .recurrents import BfrbInput
from .tasks import AbstractTaskFactory, TaskType, get_task_factory

__all__ = [
    "AbstractLiquidRecurrent",
    "AbstractTaskFactory",
    "ActivationFunction",
    "BfrbInput",
    "TaskType",
    "get_activation_fn",
    "get_task_factory",
]


class ActivationFunction(StrEnum):
    MISH = "mish"
    TANH = "tanh"
    SIGMOID = "sigmoid"
    RELU = "relu"
    GELU = "gelu"
    LEAKY_RELU = "leaky_relu"
    HARD_TANH = "hard_tanh"


_ACT_FN_DICT: Final[dict[ActivationFunction, Callable[[th.Tensor], th.Tensor]]] = {
    ActivationFunction.MISH: th_f.mish,
    ActivationFunction.RELU: th_f.relu,
    ActivationFunction.SIGMOID: th_f.sigmoid,
    ActivationFunction.TANH: th_f.tanh,
    ActivationFunction.LEAKY_RELU: th_f.leaky_relu,
    ActivationFunction.GELU: th_f.gelu,
    ActivationFunction.HARD_TANH: th_f.hardtanh,
}


def get_activation_fn(act_fn: ActivationFunction) -> Callable[[th.Tensor], th.Tensor]:
    return _ACT_FN_DICT[act_fn]
