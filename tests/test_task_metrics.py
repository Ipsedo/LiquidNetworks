import pytest
import torch as th
from torch.nn import functional as th_f

from liquid_networks.networks import TaskType, get_task_factory
from liquid_networks.networks.task_metrics import (
    AbstractTaskMetric,
    ClassificationMetric,
    RegressionMetric,
    SoftClassificationMetric,
)


def _logits(classes: th.Tensor, nb_classes: int) -> th.Tensor:
    return th_f.one_hot(classes, nb_classes).float() * 10.0


def _results(
    metric: AbstractTaskMetric, outputs: th.Tensor, targets: th.Tensor
) -> dict[str, float]:
    metric.add(outputs, targets)
    return metric.results()


@pytest.mark.parametrize("task_type", list(TaskType))
def test_registry_fresh_instance(task_type: TaskType) -> None:
    task_factory = get_task_factory(task_type)({})
    assert task_factory.get_task_metric() is not task_factory.get_task_metric()


@pytest.mark.parametrize("batch_size", [3, 8])
@pytest.mark.parametrize("nb_classes", [2, 6])
def test_classification_perfect(batch_size: int, nb_classes: int) -> None:
    targets = th.randint(0, nb_classes, (batch_size,))
    results = _results(ClassificationMetric(), _logits(targets, nb_classes), targets)

    assert results["accuracy"] == pytest.approx(1.0)
    assert results["macro_f1"] == pytest.approx(1.0)


def test_classification_hand_computed() -> None:
    targets = th.tensor([0, 0, 1, 1, 2, 2])
    predicted = th.tensor([0, 1, 1, 1, 0, 0])
    results = _results(ClassificationMetric(), _logits(predicted, 3), targets)

    assert results["accuracy"] == pytest.approx(0.5)
    assert results["macro_f1"] == pytest.approx((0.4 + 0.8 + 0.0) / 3)
    assert results["recall_0"] == pytest.approx(0.5)
    assert results["recall_1"] == pytest.approx(1.0)
    assert results["recall_2"] == pytest.approx(0.0)


def test_classification_absent_class() -> None:
    targets = th.tensor([0, 0, 1])
    predicted = th.tensor([0, 2, 1])
    results = _results(ClassificationMetric(), _logits(predicted, 4), targets)

    assert "recall_2" not in results
    assert "recall_3" not in results
    assert results["macro_f1"] == pytest.approx((2 / 3 + 1.0 + 0.0) / 3)


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("time_steps", [3, 5])
def test_classification_time_series(batch_size: int, time_steps: int) -> None:
    outputs = th.randn(batch_size, time_steps, 4)
    targets = th.randint(0, 4, (batch_size, time_steps))

    flat = _results(ClassificationMetric(), outputs.flatten(0, 1), targets.flatten(0, 1))

    assert _results(ClassificationMetric(), outputs, targets) == pytest.approx(flat)


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("nb_classes", [3, 6])
def test_soft_classification_perfect(batch_size: int, nb_classes: int) -> None:
    targets = th.softmax(th.randn(batch_size, nb_classes), dim=-1)
    results = _results(SoftClassificationMetric(), targets.log(), targets)

    assert results["kl_div"] == pytest.approx(0.0, abs=1e-6)
    assert results["accuracy"] == pytest.approx(1.0)


def test_soft_classification_zero_target() -> None:
    targets = th.tensor([[1.0, 0.0]])
    outputs = th.tensor([[0.0, 0.0]])
    results = _results(SoftClassificationMetric(), outputs, targets)

    assert results["kl_div"] == pytest.approx(th.log(th.tensor(2.0)).item())


@pytest.mark.parametrize("shape", [(4, 3), (4, 5, 1)])
def test_regression_perfect(shape: tuple[int, ...]) -> None:
    targets = th.randn(*shape)
    results = _results(RegressionMetric(), targets.clone(), targets)

    assert results["mse"] == pytest.approx(0.0)
    assert results["mae"] == pytest.approx(0.0)
    assert results["r2"] == pytest.approx(1.0)


def test_regression_hand_computed() -> None:
    targets = th.tensor([1.0, 2.0, 3.0])
    outputs = th.tensor([2.0, 2.0, 2.0])
    results = _results(RegressionMetric(), outputs, targets)

    assert results["mse"] == pytest.approx(2 / 3)
    assert results["mae"] == pytest.approx(2 / 3)
    assert results["r2"] == pytest.approx(0.0)


@pytest.mark.parametrize(
    "metric_type, outputs, targets",
    [
        (ClassificationMetric, th.randn(8, 5), th.randint(0, 5, (8,))),
        (SoftClassificationMetric, th.randn(8, 6), th.softmax(th.randn(8, 6), dim=-1)),
        (RegressionMetric, th.randn(8, 4, 1), th.randn(8, 4, 1)),
    ],
)
def test_batch_split_invariance(
    metric_type: type[AbstractTaskMetric], outputs: th.Tensor, targets: th.Tensor
) -> None:
    split = metric_type()
    split.add(outputs[:4], targets[:4])
    split.add(outputs[4:], targets[4:])

    assert split.results() == pytest.approx(_results(metric_type(), outputs, targets))
