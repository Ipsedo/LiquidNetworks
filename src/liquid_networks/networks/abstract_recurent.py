from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from statistics import mean
from typing import override

import torch as th
from torch import nn

from liquid_networks.factory import BaseFactory

from .liquid_cell import LiquidCell


@dataclass(frozen=True)
class EncodedSequence:
    # (batch, time, features)
    values: th.Tensor
    # (batch, time), nominal sampling periods
    delta_t: th.Tensor

    def __post_init__(self) -> None:
        assert (
            len(self.values.size()) == 3
        ), "Encoded values need to have 3 dimensions (Batch, Time, Features)"
        assert (
            self.values.size()[:2] == self.delta_t.size()
        ), "Encoded delta_t needs to match the (Batch, Time) dimensions of the values"

    def with_trailing_token(self, token: th.Tensor) -> EncodedSequence:
        # token: (1, 1, features), appended with delta_t = 1
        b = self.values.size(0)
        return EncodedSequence(
            th.cat([self.values, token.repeat(b, 1, 1)], dim=1),
            th.cat([self.delta_t, th.ones(b, 1, device=self.delta_t.device)], dim=1),
        )


class AbstractLiquidRecurrent[T](ABC, nn.Module):
    def __init__(
        self,
        neuron_number: int,
        input_size: int,
        unfolding_steps: int,
        activation_function: Callable[[th.Tensor], th.Tensor],
    ) -> None:
        super().__init__()

        self.__cell = LiquidCell(neuron_number, input_size, unfolding_steps, activation_function)

        self.__neuron_number = neuron_number

    def _get_first_x(self, batch_size: int) -> th.Tensor:
        return 1e-1 * th.randn(
            batch_size,
            self.__neuron_number,
            device=next(self.parameters()).device,
        )

    @property
    def _activation_function(self) -> Callable[[th.Tensor], th.Tensor]:
        return self.__cell.activation_function

    @abstractmethod
    def _process_input(self, i: T, delta_t: th.Tensor) -> EncodedSequence:
        pass

    @abstractmethod
    def _output_processing(self, out: th.Tensor) -> th.Tensor:
        pass

    @abstractmethod
    def _sequence_processing(self, outputs: list[th.Tensor], delta_t: th.Tensor) -> th.Tensor:
        # delta_t: (batch, time), one step per output
        pass

    @override
    def forward(self, i: T, delta_t: th.Tensor) -> th.Tensor:
        # delta_t: (batch, time), nominal sampling periods
        encoded = self._process_input(i, delta_t)
        x_t = self._get_first_x(encoded.values.size(0))

        results = []

        for t in range(encoded.values.size(1)):
            x_t = self.__cell(x_t, encoded.values[:, t, :], encoded.delta_t[:, t])
            results.append(self._output_processing(x_t))

        return self._sequence_processing(results, encoded.delta_t)

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def grad_norm(self) -> float:
        return mean(float(p.grad.norm().item()) for p in self.parameters() if p.grad is not None)


class AbstractLiquidRecurrentFactory[T](BaseFactory, ABC):
    @abstractmethod
    def get_recurrent(
        self,
        neuron_number: int,
        unfolding_steps: int,
        act_fn: Callable[[th.Tensor], th.Tensor],
    ) -> AbstractLiquidRecurrent[T]:
        pass
