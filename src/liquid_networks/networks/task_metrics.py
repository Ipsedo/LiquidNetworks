from abc import ABC, abstractmethod
from typing import override

import torch as th
from torch.nn import functional as th_f


class AbstractTaskMetric(ABC):
    @abstractmethod
    def add(self, outputs: th.Tensor, targets: th.Tensor) -> None:
        pass

    @abstractmethod
    def results(self) -> dict[str, float]:
        pass


class ClassificationMetric(AbstractTaskMetric):
    def __init__(self) -> None:
        # (C, C), rows = true class, columns = predicted class
        self.__confusion = th.zeros(0, 0, dtype=th.long)

    @override
    def add(self, outputs: th.Tensor, targets: th.Tensor) -> None:
        nb_classes = outputs.size(-1)
        predicted = outputs.argmax(dim=-1).flatten().cpu()
        true = targets.flatten().cpu()

        if self.__confusion.numel() == 0:
            self.__confusion = th.zeros(nb_classes, nb_classes, dtype=th.long)

        self.__confusion += th.bincount(
            true * nb_classes + predicted, minlength=nb_classes * nb_classes
        ).view(nb_classes, nb_classes)

    @override
    def results(self) -> dict[str, float]:
        diagonal = self.__confusion.diagonal().double()
        true_counts = self.__confusion.sum(dim=1).double()
        predicted_counts = self.__confusion.sum(dim=0).double()

        involved = (true_counts + predicted_counts) > 0
        f1 = 2 * diagonal[involved] / (true_counts[involved] + predicted_counts[involved])

        return {
            "accuracy": (diagonal.sum() / true_counts.sum()).item(),
            "macro_f1": f1.mean().item(),
            **{
                f"recall_{i}": (diagonal[i] / true_counts[i]).item()
                for i in range(true_counts.size(0))
                if true_counts[i] > 0
            },
        }


class SoftClassificationMetric(AbstractTaskMetric):
    def __init__(self) -> None:
        self.__kl_sum = 0.0
        self.__nb_correct = 0
        self.__nb_examples = 0

    @override
    def add(self, outputs: th.Tensor, targets: th.Tensor) -> None:
        log_proba = th_f.log_softmax(outputs, dim=-1)
        kl = (th.special.xlogy(targets, targets) - targets * log_proba).sum(dim=-1)

        self.__kl_sum += kl.sum().item()
        self.__nb_correct += int((outputs.argmax(dim=-1) == targets.argmax(dim=-1)).sum().item())
        self.__nb_examples += kl.numel()

    @override
    def results(self) -> dict[str, float]:
        return {
            "kl_div": self.__kl_sum / self.__nb_examples,
            "accuracy": self.__nb_correct / self.__nb_examples,
        }


class RegressionMetric(AbstractTaskMetric):
    def __init__(self) -> None:
        self.__nb_elements = 0
        self.__sum_squared_error = 0.0
        self.__sum_absolute_error = 0.0
        self.__sum_target = 0.0
        self.__sum_squared_target = 0.0

    @override
    def add(self, outputs: th.Tensor, targets: th.Tensor) -> None:
        error = outputs.double() - targets.double()
        targets_double = targets.double()

        self.__nb_elements += targets.numel()
        self.__sum_squared_error += error.square().sum().item()
        self.__sum_absolute_error += error.abs().sum().item()
        self.__sum_target += targets_double.sum().item()
        self.__sum_squared_target += targets_double.square().sum().item()

    @override
    def results(self) -> dict[str, float]:
        total_sum_squares = self.__sum_squared_target - self.__sum_target**2 / self.__nb_elements

        return {
            "mse": self.__sum_squared_error / self.__nb_elements,
            "mae": self.__sum_absolute_error / self.__nb_elements,
            "r2": 1.0 - self.__sum_squared_error / total_sum_squares,
        }
