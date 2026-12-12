from enum import StrEnum
from typing import Callable, Final

import torch as th
from torch.nn import functional as th_f

from .abstract_recurent import AbstractLiquidRecurrent, AbstractLiquidRecurrentFactory
from .losses import (
    LossFunctionType,
    cross_entropy,
    cross_entropy_time_series,
    kl_div,
    mse_loss_time_series,
)
from .recurrents import (
    BfrbFeaturesOnlyLiquidRecurrentFactory,
    BfrbInput,
    BfrbLiquidRecurrentFactory,
    BrainActivityLiquidRecurrentFactory,
    LastLiquidRecurrentFactory,
    LiquidRecurrentFactory,
    SigmoidLiquidRecurrentFactory,
    SoftplusLiquidRecurrentFactory,
)
from .task_metrics import (
    AbstractTaskMetric,
    ClassificationMetric,
    RegressionMetric,
    SoftClassificationMetric,
)

ModelFactoryConstructor = Callable[
    [dict[str, str]],
    AbstractLiquidRecurrentFactory,
]


class TaskType(StrEnum):
    REGRESSION = "regression"
    POSITIVE_REGRESSION = "positive_regression"
    CLASSIFICATION = "classification"
    MULTI_LABELS = "multi_labels"
    LAST_CLASSIFICATION = "last_classification"
    BRAIN_ACTIVITY = "brain_activity"
    BFRB = "bfrb"
    BFRB_FEATURES = "bfrb_features"


class ActivationFunction(StrEnum):
    MISH = "mish"
    TANH = "tanh"
    SIGMOID = "sigmoid"
    RELU = "relu"
    GELU = "gelu"
    LEAKY_RELU = "leaky_relu"
    HARD_TANH = "hard_tanh"


_MODEL_DICT: Final[dict[TaskType, ModelFactoryConstructor]] = {
    TaskType.REGRESSION: LiquidRecurrentFactory,
    TaskType.POSITIVE_REGRESSION: SoftplusLiquidRecurrentFactory,
    TaskType.CLASSIFICATION: LiquidRecurrentFactory,
    TaskType.MULTI_LABELS: SigmoidLiquidRecurrentFactory,
    TaskType.LAST_CLASSIFICATION: LastLiquidRecurrentFactory,
    TaskType.BRAIN_ACTIVITY: BrainActivityLiquidRecurrentFactory,
    TaskType.BFRB: BfrbLiquidRecurrentFactory,
    TaskType.BFRB_FEATURES: BfrbFeaturesOnlyLiquidRecurrentFactory,
}

_LOSS_DICT: Final[dict[TaskType, LossFunctionType]] = {
    TaskType.REGRESSION: mse_loss_time_series,
    TaskType.POSITIVE_REGRESSION: mse_loss_time_series,
    TaskType.CLASSIFICATION: cross_entropy_time_series,
    TaskType.MULTI_LABELS: mse_loss_time_series,
    TaskType.LAST_CLASSIFICATION: cross_entropy,
    TaskType.BRAIN_ACTIVITY: kl_div,
    TaskType.BFRB: cross_entropy,
    TaskType.BFRB_FEATURES: cross_entropy,
}

_TASK_METRIC_DICT: Final[dict[TaskType, Callable[[], AbstractTaskMetric]]] = {
    TaskType.REGRESSION: RegressionMetric,
    TaskType.POSITIVE_REGRESSION: RegressionMetric,
    TaskType.CLASSIFICATION: ClassificationMetric,
    TaskType.MULTI_LABELS: RegressionMetric,
    TaskType.LAST_CLASSIFICATION: ClassificationMetric,
    TaskType.BRAIN_ACTIVITY: SoftClassificationMetric,
    TaskType.BFRB: ClassificationMetric,
    TaskType.BFRB_FEATURES: ClassificationMetric,
}

_ACT_FN_DICT: Final[dict[ActivationFunction, Callable[[th.Tensor], th.Tensor]]] = {
    ActivationFunction.MISH: th_f.mish,
    ActivationFunction.RELU: th_f.relu,
    ActivationFunction.SIGMOID: th_f.sigmoid,
    ActivationFunction.TANH: th_f.tanh,
    ActivationFunction.LEAKY_RELU: th_f.leaky_relu,
    ActivationFunction.GELU: th_f.gelu,
    ActivationFunction.HARD_TANH: th_f.hardtanh,
}


def get_model_constructor(task_type: TaskType) -> ModelFactoryConstructor:
    return _MODEL_DICT[task_type]


def get_loss_function(task_type: TaskType) -> LossFunctionType:
    return _LOSS_DICT[task_type]


def get_activation_fn(act_fn: ActivationFunction) -> Callable[[th.Tensor], th.Tensor]:
    return _ACT_FN_DICT[act_fn]


def get_task_metric(task_type: TaskType) -> AbstractTaskMetric:
    return _TASK_METRIC_DICT[task_type]()
