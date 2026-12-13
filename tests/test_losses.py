import pytest
import torch as th

from liquid_networks.networks import TaskType, get_task_factory
from liquid_networks.networks.losses import kl_div
from liquid_networks.networks.task_metrics import SoftClassificationMetric


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("nb_classes", [3, 6])
def test_kl_div_zero_at_target(batch_size: int, nb_classes: int) -> None:
    targets = th.softmax(th.randn(batch_size, nb_classes), dim=-1)

    assert kl_div(targets.log(), targets, "sum").item() == pytest.approx(0.0, abs=1e-5)


@pytest.mark.parametrize("batch_size", [2, 4])
def test_kl_div_matches_task_metric(batch_size: int) -> None:
    outputs = th.randn(batch_size, 6)
    targets = th.softmax(th.randn(batch_size, 6), dim=-1)
    targets[0] = th.tensor([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])

    metric = SoftClassificationMetric()
    metric.add(outputs, targets)

    assert kl_div(outputs, targets, "batchmean").item() == pytest.approx(
        metric.results()["kl_div"], rel=1e-5
    )


@pytest.mark.parametrize("batch_size", [2, 4])
def test_brain_activity_loss_soft_targets(batch_size: int) -> None:
    outputs = th.randn(batch_size, 6, requires_grad=True)
    targets = th.softmax(th.randn(batch_size, 6), dim=-1)

    loss_fn = get_task_factory(TaskType.BRAIN_ACTIVITY)({}).get_loss_function()
    loss_fn(outputs, targets, "sum").backward()

    assert outputs.grad is not None
    assert th.allclose(outputs.grad, th.softmax(outputs.detach(), dim=-1) - targets, atol=1e-6)
