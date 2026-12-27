from collections.abc import Callable
from dataclasses import dataclass
from typing import override

import torch as th
from torch import nn

from ..abstract_recurent import (
    AbstractLiquidRecurrent,
    AbstractLiquidRecurrentFactory,
    EncodedSequence,
)
from ..function import ActFnModule

# With grids


@dataclass(frozen=True)
class BfrbInput:
    # (batch, time, 5, 8, 8)
    grids: th.Tensor
    # (batch, time, 12)
    features: th.Tensor

    def to(self, device: th.device) -> BfrbInput:
        return BfrbInput(self.grids.to(device), self.features.to(device))


class BfrbLiquidRecurrent(AbstractLiquidRecurrent[BfrbInput]):
    def __init__(
        self,
        neuron_number: int,
        unfolding_steps: int,
        activation_function: Callable[[th.Tensor], th.Tensor],
        dropout: float,
    ) -> None:
        channels = [
            (self.nb_grids, 16),
            (16, 32),
            (32, 64),
        ]

        ltc_input_size = self.nb_features + channels[-1][1]

        super().__init__(neuron_number, ltc_input_size, unfolding_steps, activation_function)

        self.__grid_encoder = nn.Sequential(
            *[
                nn.Sequential(
                    nn.Conv2d(c_i, c_o, kernel_size=3, stride=2, padding=1),
                    ActFnModule(self._activation_function),
                    nn.GroupNorm(1, c_o, affine=True),
                )
                for c_i, c_o in channels
            ]
        )

        self.__to_output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(neuron_number, self.output_size),
        )

        self.__cls_token = nn.Parameter(th.zeros(1, 1, ltc_input_size))

    @override
    def _process_input(self, i: BfrbInput, delta_t: th.Tensor) -> EncodedSequence:
        b, t = i.grids.size()[:2]

        encoded_grids = th.unflatten(
            self.__grid_encoder(i.grids.flatten(0, 1)).flatten(1, -1), 0, (b, t)
        )

        return EncodedSequence(
            th.cat([encoded_grids, i.features], dim=-1), delta_t
        ).with_trailing_token(self.__cls_token)

    @override
    def _output_processing(self, out: th.Tensor) -> th.Tensor:
        logits: th.Tensor = self.__to_output(out)
        return logits

    @override
    def _sequence_processing(self, outputs: list[th.Tensor], delta_t: th.Tensor) -> th.Tensor:
        return outputs[-1]

    @property
    def nb_grids(self) -> int:
        return 5

    @property
    def grid_size(self) -> tuple[int, int]:
        return 8, 8

    @property
    def nb_features(self) -> int:
        return 12

    @property
    def output_size(self) -> int:
        return 18


class BfrbLiquidRecurrentFactory(AbstractLiquidRecurrentFactory[BfrbInput]):
    @override
    def get_recurrent(
        self,
        neuron_number: int,
        unfolding_steps: int,
        act_fn: Callable[[th.Tensor], th.Tensor],
    ) -> AbstractLiquidRecurrent[BfrbInput]:
        return BfrbLiquidRecurrent(
            neuron_number, unfolding_steps, act_fn, self._get_config("dropout", float)
        )


# Without grids


class BfrbFeaturesOnlyLiquidRecurrent(AbstractLiquidRecurrent[th.Tensor]):
    def __init__(
        self,
        neuron_number: int,
        unfolding_steps: int,
        activation_function: Callable[[th.Tensor], th.Tensor],
        dropout: float,
    ) -> None:
        super().__init__(
            neuron_number,
            self.nb_features,
            unfolding_steps,
            activation_function,
        )

        self.__to_output = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(neuron_number, self.output_size),
        )

        self.__attention_score = nn.Linear(neuron_number, 1)

    @override
    def _output_processing(self, out: th.Tensor) -> th.Tensor:
        return out

    @override
    def _process_input(self, i: th.Tensor, delta_t: th.Tensor) -> EncodedSequence:
        return EncodedSequence(i, delta_t)

    @override
    def _sequence_processing(self, outputs: list[th.Tensor], delta_t: th.Tensor) -> th.Tensor:
        stacked_output = th.stack(outputs, dim=1)

        # softmax weighted by delta_t: a step with delta_t = 0 weighs 0
        weights = th.softmax(
            self.__attention_score(stacked_output) + delta_t.log().unsqueeze(-1), dim=1
        )

        pooled_output = th.sum(stacked_output * weights, dim=1)

        logits: th.Tensor = self.__to_output(pooled_output)
        return logits

    @property
    def nb_features(self) -> int:
        return 12

    @property
    def output_size(self) -> int:
        return 18


class BfrbFeaturesOnlyLiquidRecurrentFactory(AbstractLiquidRecurrentFactory[th.Tensor]):
    @override
    def get_recurrent(
        self,
        neuron_number: int,
        unfolding_steps: int,
        act_fn: Callable[[th.Tensor], th.Tensor],
    ) -> AbstractLiquidRecurrent[th.Tensor]:
        return BfrbFeaturesOnlyLiquidRecurrent(
            neuron_number, unfolding_steps, act_fn, self._get_config("dropout", float)
        )
