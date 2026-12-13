import pytest

from liquid_networks.networks import AbstractTaskFactory, TaskType, get_task_factory
from liquid_networks.networks.losses import (
    LossFunctionType,
    cross_entropy,
    cross_entropy_time_series,
    kl_div,
    mse_loss_time_series,
)
from liquid_networks.networks.task_metrics import (
    AbstractTaskMetric,
    ClassificationMetric,
    RegressionMetric,
    SoftClassificationMetric,
)


@pytest.mark.parametrize(
    "task_type, loss_fn, metric_type",
    [
        (TaskType.REGRESSION, mse_loss_time_series, RegressionMetric),
        (TaskType.POSITIVE_REGRESSION, mse_loss_time_series, RegressionMetric),
        (TaskType.CLASSIFICATION, cross_entropy_time_series, ClassificationMetric),
        (TaskType.MULTI_LABELS, mse_loss_time_series, RegressionMetric),
        (TaskType.LAST_CLASSIFICATION, cross_entropy, ClassificationMetric),
        (TaskType.BRAIN_ACTIVITY, kl_div, SoftClassificationMetric),
        (TaskType.BFRB, cross_entropy, ClassificationMetric),
        (TaskType.BFRB_FEATURES, cross_entropy, ClassificationMetric),
    ],
)
def test_task_factory_products(
    task_type: TaskType, loss_fn: LossFunctionType, metric_type: type[AbstractTaskMetric]
) -> None:
    task_factory = get_task_factory(task_type)({})

    assert isinstance(task_factory, AbstractTaskFactory)
    assert task_factory.get_loss_function() is loss_fn
    assert isinstance(task_factory.get_task_metric(), metric_type)


@pytest.mark.parametrize("task_type", list(TaskType))
def test_every_task_type_has_a_factory(task_type: TaskType) -> None:
    assert issubclass(get_task_factory(task_type), AbstractTaskFactory)
