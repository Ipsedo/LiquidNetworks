from collections.abc import Callable
from typing import override

import torch as th
from torch import nn
from torch.nn import functional as th_f


class CellModel(nn.Module):
    def __init__(
        self,
        neuron_number: int,
        input_size: int,
        activation_function: Callable[[th.Tensor], th.Tensor],
    ) -> None:
        super().__init__()

        std = 1e-1

        def __init_weights(w: th.Tensor) -> None:
            th.nn.init.normal_(w, 0.0, std)

        self.__weights = nn.Linear(input_size, neuron_number, bias=False)
        self.__recurrent_weights = nn.Linear(neuron_number, neuron_number, bias=False)
        self.__biases = nn.Parameter(th.zeros(1, neuron_number))

        self.__activation_function = activation_function

        __init_weights(self.weight)
        __init_weights(self.recurrent_weight)

    @override
    def forward(self, x_t: th.Tensor, input_t: th.Tensor) -> th.Tensor:
        # x_t: (batch, input_size)
        return self.__activation_function(
            self.__recurrent_weights(x_t) + self.__weights(input_t) + self.__biases
        )

    @property
    def activation_function(self) -> Callable[[th.Tensor], th.Tensor]:
        return self.__activation_function

    @property
    def weight(self) -> th.Tensor:
        return self.__weights.weight

    @property
    def recurrent_weight(self) -> th.Tensor:
        return self.__recurrent_weights.weight

    @property
    def bias(self) -> th.Tensor:
        return self.__biases


class LiquidCell(nn.Module):
    def __init__(
        self,
        neuron_number: int,
        input_size: int,
        unfolding_steps: int,
        activation_function: Callable[[th.Tensor], th.Tensor],
    ) -> None:
        super().__init__()

        self.__a = nn.Parameter(th.ones(1, neuron_number))
        self.__raw_tau = nn.Parameter(th.zeros(1, neuron_number))

        self.__f = CellModel(neuron_number, input_size, activation_function)

        self.__unfolding_steps = unfolding_steps

    @property
    def __tau(self) -> th.Tensor:
        # pylint: disable=not-callable
        return th_f.softplus(self.__raw_tau) + 1e-3

    @override
    def forward(self, x_t: th.Tensor, input_t: th.Tensor, delta_t: th.Tensor) -> th.Tensor:
        # delta_t: (batch,), nominal sampling periods
        x_t_next = x_t
        sub_delta_t = delta_t.unsqueeze(-1) / self.__unfolding_steps

        for _ in range(self.__unfolding_steps):
            f = self.__f(x_t_next, input_t)
            x_t_next = (x_t_next + sub_delta_t * f * self.__a) / (
                1.0 + sub_delta_t * (1.0 / self.__tau + f)
            )

        return x_t_next

    @property
    def activation_function(self) -> Callable[[th.Tensor], th.Tensor]:
        return self.__f.activation_function

    @property
    def a(self) -> th.Tensor:
        return self.__a

    @property
    def raw_tau(self) -> th.Tensor:
        return self.__raw_tau
