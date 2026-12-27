from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from typing import Final, override

import torch as th

from ..factory import BaseFactory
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


class TaskType(StrEnum):
    REGRESSION = "regression"
    POSITIVE_REGRESSION = "positive_regression"
    CLASSIFICATION = "classification"
    MULTI_LABELS = "multi_labels"
    LAST_CLASSIFICATION = "last_classification"
    BRAIN_ACTIVITY = "brain_activity"
    BFRB = "bfrb"
    BFRB_FEATURES = "bfrb_features"


class AbstractTaskFactory(BaseFactory, ABC):
    @abstractmethod
    def get_recurrent(
        self,
        neuron_number: int,
        unfolding_steps: int,
        act_fn: Callable[[th.Tensor], th.Tensor],
    ) -> AbstractLiquidRecurrent:
        pass

    @abstractmethod
    def get_loss_function(self) -> LossFunctionType:
        pass

    @abstractmethod
    def get_task_metric(self) -> AbstractTaskMetric:
        pass


class ComposedTaskFactory(AbstractTaskFactory):
    def __init__(
        self,
        config: dict[str, str],
        recurrent_factory: Callable[[dict[str, str]], AbstractLiquidRecurrentFactory],
        loss_fn: LossFunctionType,
        task_metric: Callable[[], AbstractTaskMetric],
    ) -> None:
        super().__init__(config)
        self.__recurrent_factory = recurrent_factory(config)
        self.__loss_fn = loss_fn
        self.__task_metric = task_metric

    @override
    def get_recurrent(
        self,
        neuron_number: int,
        unfolding_steps: int,
        act_fn: Callable[[th.Tensor], th.Tensor],
    ) -> AbstractLiquidRecurrent:
        return self.__recurrent_factory.get_recurrent(neuron_number, unfolding_steps, act_fn)

    @override
    def get_loss_function(self) -> LossFunctionType:
        return self.__loss_fn

    @override
    def get_task_metric(self) -> AbstractTaskMetric:
        return self.__task_metric()


class RegressionTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(config, LiquidRecurrentFactory, mse_loss_time_series, RegressionMetric)


class PositiveRegressionTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(
            config, SoftplusLiquidRecurrentFactory, mse_loss_time_series, RegressionMetric
        )


class ClassificationTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(
            config, LiquidRecurrentFactory, cross_entropy_time_series, ClassificationMetric
        )


class MultiLabelsTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(
            config, SigmoidLiquidRecurrentFactory, mse_loss_time_series, RegressionMetric
        )


class LastClassificationTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(config, LastLiquidRecurrentFactory, cross_entropy, ClassificationMetric)


class BrainActivityTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(
            config, BrainActivityLiquidRecurrentFactory, kl_div, SoftClassificationMetric
        )


class BfrbTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(config, BfrbLiquidRecurrentFactory, cross_entropy, ClassificationMetric)


class BfrbFeaturesTaskFactory(ComposedTaskFactory):
    def __init__(self, config: dict[str, str]) -> None:
        super().__init__(
            config, BfrbFeaturesOnlyLiquidRecurrentFactory, cross_entropy, ClassificationMetric
        )


_TASK_FACTORY_DICT: Final[dict[TaskType, type[AbstractTaskFactory]]] = {
    TaskType.REGRESSION: RegressionTaskFactory,
    TaskType.POSITIVE_REGRESSION: PositiveRegressionTaskFactory,
    TaskType.CLASSIFICATION: ClassificationTaskFactory,
    TaskType.MULTI_LABELS: MultiLabelsTaskFactory,
    TaskType.LAST_CLASSIFICATION: LastClassificationTaskFactory,
    TaskType.BRAIN_ACTIVITY: BrainActivityTaskFactory,
    TaskType.BFRB: BfrbTaskFactory,
    TaskType.BFRB_FEATURES: BfrbFeaturesTaskFactory,
}


def get_task_factory(task_type: TaskType) -> type[AbstractTaskFactory]:
    return _TASK_FACTORY_DICT[task_type]
