import pytest
import torch as th

from liquid_networks.networks.abstract_recurent import EncodedSequence
from liquid_networks.networks.liquid_cell import CellModel, LiquidCell
from liquid_networks.networks.recurrents.bfrb import (
    BfrbFeaturesOnlyLiquidRecurrent,
    BfrbInput,
    BfrbLiquidRecurrent,
)
from liquid_networks.networks.recurrents.brain_activity import (
    BrainActivityLiquidRecurrent,
    CausalConvBlock,
)
from liquid_networks.networks.recurrents.simple import LiquidRecurrent
from liquid_networks.networks.recurrents.variants import LastLiquidRecurrent


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("neuron_number", [2, 4])
@pytest.mark.parametrize("input_size", [2, 4])
def test_f(batch_size: int, neuron_number: int, input_size: int) -> None:
    m = CellModel(neuron_number, input_size, th.tanh)

    x_t = th.randn(batch_size, neuron_number)
    input_t = th.randn(batch_size, input_size)

    out = m(x_t, input_t)

    assert len(out.size()) == 2
    assert out.size(0) == batch_size
    assert out.size(1) == neuron_number


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("neuron_number", [2, 4])
@pytest.mark.parametrize("input_size", [2, 4])
@pytest.mark.parametrize("unfolding_steps", [2, 4])
def test_cell(batch_size: int, neuron_number: int, input_size: int, unfolding_steps: int) -> None:
    c = LiquidCell(neuron_number, input_size, unfolding_steps, th.tanh)

    x_t = th.randn(batch_size, neuron_number)
    input_t = th.randn(batch_size, input_size)

    out = c(x_t, input_t, th.rand(batch_size))

    assert len(out.size()) == 2
    assert out.size(0) == batch_size
    assert out.size(1) == neuron_number


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("neuron_number", [2, 4])
@pytest.mark.parametrize("input_size", [2, 4])
@pytest.mark.parametrize("unfolding_steps", [2, 4])
@pytest.mark.parametrize("time_steps", [2, 4])
@pytest.mark.parametrize("output_size", [2, 4])
def test_recurrent(
    batch_size: int,
    neuron_number: int,
    input_size: int,
    unfolding_steps: int,
    time_steps: int,
    output_size: int,
) -> None:
    r = LiquidRecurrent(neuron_number, input_size, unfolding_steps, th.tanh, output_size)

    input_t = th.randn(batch_size, time_steps, input_size)

    out = r(input_t, th.rand(batch_size, time_steps))

    assert len(out.size()) == 3
    assert out.size(0) == batch_size
    assert out.size(1) == time_steps
    assert out.size(2) == output_size


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("neuron_number", [2, 4])
@pytest.mark.parametrize("input_size", [2, 4])
@pytest.mark.parametrize("unfolding_steps", [2, 4])
@pytest.mark.parametrize("time_steps", [512, 256])
@pytest.mark.parametrize("output_size", [2, 4])
def test_recurrent_single(
    batch_size: int,
    neuron_number: int,
    input_size: int,
    unfolding_steps: int,
    time_steps: int,
    output_size: int,
) -> None:
    r = LastLiquidRecurrent(neuron_number, input_size, unfolding_steps, th.tanh, output_size)

    input_t = th.randn(batch_size, time_steps, input_size)

    out = r(input_t, th.rand(batch_size, time_steps))

    assert len(out.size()) == 2
    assert out.size(0) == batch_size
    assert out.size(1) == output_size


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("neuron_number", [2, 4])
@pytest.mark.parametrize("input_size", [2, 4])
@pytest.mark.parametrize("unfolding_steps", [2, 4])
@pytest.mark.parametrize("time_steps", [512, 256])
@pytest.mark.parametrize("nb_layer", [2, 4])
@pytest.mark.parametrize("factor", [1.0, 1.5])
def test_recurrent_brain_activity(
    batch_size: int,
    neuron_number: int,
    input_size: int,
    unfolding_steps: int,
    time_steps: int,
    nb_layer: int,
    factor: float,
) -> None:
    r = BrainActivityLiquidRecurrent(
        neuron_number,
        input_size,
        unfolding_steps,
        th.tanh,
        nb_layer,
        factor,
    )

    input_t = th.randn(batch_size, time_steps, input_size)

    out = r(input_t, th.rand(batch_size, time_steps))

    assert len(out.size()) == 2
    assert out.size(0) == batch_size
    assert out.size(1) == 6


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("neuron_number", [2, 4])
@pytest.mark.parametrize("unfolding_steps", [2, 4])
@pytest.mark.parametrize("time_steps", [512, 256])
def test_recurrent_bfrb(
    batch_size: int,
    neuron_number: int,
    unfolding_steps: int,
    time_steps: int,
) -> None:
    r = BfrbLiquidRecurrent(neuron_number, unfolding_steps, th.tanh, 0.1)

    input_grids = th.randn(batch_size, time_steps, r.nb_grids, *r.grid_size)
    input_features = th.randn(batch_size, time_steps, r.nb_features)

    out = r(BfrbInput(input_grids, input_features), th.rand(batch_size, time_steps))

    assert len(out.size()) == 2
    assert out.size(0) == batch_size
    assert out.size(1) == r.output_size


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("neuron_number", [2, 4])
@pytest.mark.parametrize("unfolding_steps", [1, 6])
def test_cell_zero_delta_t_is_identity(
    batch_size: int, neuron_number: int, unfolding_steps: int
) -> None:
    c = LiquidCell(neuron_number, 3, unfolding_steps, th.tanh)

    x_t = th.randn(batch_size, neuron_number)

    out = c(x_t, th.randn(batch_size, 3), th.zeros(batch_size))

    assert th.equal(out, x_t)


@pytest.mark.parametrize("batch_size", [2, 4])
@pytest.mark.parametrize("time_steps", [7, 8])
def test_conv_block_preserves_elapsed_time(batch_size: int, time_steps: int) -> None:
    block = CausalConvBlock(3, 5, th.tanh)

    delta_t = th.rand(batch_size, time_steps)

    out = block(EncodedSequence(th.randn(batch_size, time_steps, 3), delta_t))

    assert out.values.size(2) == 5
    # output j sits on input 2j
    last_kept = 2 * (out.values.size(1) - 1)
    assert th.allclose(out.delta_t.sum(dim=1), delta_t[:, : last_kept + 1].sum(dim=1))


def test_bfrb_output_depends_on_grids() -> None:
    r = BfrbLiquidRecurrent(8, 2, th.tanh, 0.0)
    features = th.randn(2, 6, r.nb_features)
    delta_t = th.ones(2, 6)

    outputs = []
    for _ in range(2):
        grids = th.randn(2, 6, r.nb_grids, *r.grid_size)
        # same initial state for both grids
        with th.random.fork_rng():
            th.manual_seed(0)
            outputs.append(r(BfrbInput(grids, features), delta_t))

    assert (outputs[0] - outputs[1]).abs().max() > 1e-4


@pytest.mark.parametrize("nb_pad", [1, 100])
def test_bfrb_features_ignores_padding(nb_pad: int) -> None:
    r = BfrbFeaturesOnlyLiquidRecurrent(8, 2, th.tanh, 0.0)
    features = th.randn(2, 6, r.nb_features)
    delta_t = th.ones(2, 6)

    outputs = []
    for pad in (0, nb_pad):
        padded = th.cat([th.zeros(2, pad, r.nb_features), features], dim=1)
        padded_delta_t = th.cat([th.zeros(2, pad), delta_t], dim=1)
        with th.random.fork_rng():
            th.manual_seed(0)
            outputs.append(r(padded, padded_delta_t))

    assert th.allclose(outputs[0], outputs[1], atol=1e-5)
    outputs[1].sum().backward()
    assert all(p.grad is not None and p.grad.isfinite().all() for p in r.parameters())


@pytest.mark.parametrize("time_steps", [15, 16])
def test_conv_block_is_causal(time_steps: int) -> None:
    block = CausalConvBlock(3, 5, th.tanh)
    delta_t = th.ones(2, time_steps)
    values = th.randn(2, time_steps, 3)
    changed = values.clone()
    changed[:, 8:] += 5.0

    before = block(EncodedSequence(values, delta_t)).values
    after = block(EncodedSequence(changed, delta_t)).values

    # output j sits on input 2j
    assert th.allclose(before[:, :4], after[:, :4])
    assert not th.allclose(before[:, 4:], after[:, 4:])
