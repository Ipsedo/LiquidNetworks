from collections.abc import Callable
from typing import override

import torch as th
from torch import nn
from torch.nn import functional as th_f

from ..abstract_recurent import (
    AbstractLiquidRecurrent,
    AbstractLiquidRecurrentFactory,
    EncodedSequence,
)
from ..function import ActFnModule
from .simple import LiquidRecurrent


class CausalConv1d(nn.Conv1d):
    def __init__(
        self, in_channels: int, out_channels: int, kernel_size: int, stride: int, dilation: int = 1
    ) -> None:
        super().__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
        )

    # pylint: disable=arguments-renamed
    @override
    def forward(self, x: th.Tensor) -> th.Tensor:
        return super().forward(th_f.pad(x, ((self.kernel_size[0] - 1) * self.dilation[0], 0)))


class CausalConvBlock(nn.Module):
    def __init__(
        self, in_channels: int, out_channels: int, act_fn: Callable[[th.Tensor], th.Tensor]
    ) -> None:
        super().__init__()

        self.__layers = nn.Sequential(
            CausalConv1d(in_channels, out_channels, 3, 2),
            ActFnModule(act_fn),
        )
        self.__norm = nn.LayerNorm(out_channels)

    @override
    def forward(self, sequence: EncodedSequence) -> EncodedSequence:
        # conv over (batch, channels, time); delta_t paired: time halved (ceil)
        return EncodedSequence(
            self.__norm(self.__layers(sequence.values.transpose(1, 2)).transpose(1, 2)),
            th_f.pad(sequence.delta_t, (1, 0)).unfold(-1, 2, 2).sum(-1),
        )


class BrainActivityLiquidRecurrent(LiquidRecurrent):
    def __init__(
        self,
        neuron_number: int,
        input_size: int,
        unfolding_steps: int,
        activation_function: Callable[[th.Tensor], th.Tensor],
        nb_layers: int,
        factor: float,
    ) -> None:
        channels = [
            (int(input_size * factor**i), int(input_size * factor ** (i + 1)))
            for i in range(nb_layers)
        ]

        output_size = 6

        super().__init__(
            neuron_number,
            channels[-1][1],
            unfolding_steps,
            activation_function,
            output_size,
        )

        self.__conv_blocks = nn.Sequential(
            *[CausalConvBlock(c_i, c_o, self._activation_function) for c_i, c_o in channels]
        )

        self.__cls_token = nn.Parameter(th.randn(1, 1, channels[-1][1]))

    @override
    def _process_input(self, i: th.Tensor, delta_t: th.Tensor) -> EncodedSequence:
        encoded: EncodedSequence = self.__conv_blocks(EncodedSequence(i, delta_t))
        return encoded.with_trailing_token(self.__cls_token)

    @override
    def _sequence_processing(self, outputs: list[th.Tensor], delta_t: th.Tensor) -> th.Tensor:
        return outputs[-1]


class BrainActivityLiquidRecurrentFactory(AbstractLiquidRecurrentFactory[th.Tensor]):
    @override
    def get_recurrent(
        self,
        neuron_number: int,
        unfolding_steps: int,
        act_fn: Callable[[th.Tensor], th.Tensor],
    ) -> AbstractLiquidRecurrent[th.Tensor]:
        # pylint: disable=duplicate-code
        return BrainActivityLiquidRecurrent(
            neuron_number,
            self._get_config("input_size", int),
            unfolding_steps,
            act_fn,
            self._get_config("nb_layers", int),
            self._get_config("factor", float),
        )
