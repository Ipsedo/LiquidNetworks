from pathlib import Path

import pytest
import torch as th
from torch import nn

from liquid_networks.saver import ModelSaver


@pytest.mark.parametrize(
    ("nb_steps", "save_every", "expected_steps"),
    [(0, 4, []), (1, 4, [0]), (5, 4, [0, 4]), (18, 1024, [0, 17]), (3, 1, [0, 1, 2])],
)
def test_last_step_is_saved_once(
    tmp_path: Path, nb_steps: int, save_every: int, expected_steps: list[int]
) -> None:
    module = nn.Linear(2, 2)
    saver = ModelSaver("ltc", tmp_path, module, th.optim.Adam(module.parameters()), save_every)

    for _ in range(nb_steps):
        saver.tick_save()
    saver.save_last()

    expected = {f"ltc_{s}{suffix}.pt" for s in expected_steps for suffix in ("", "_optim")}
    assert {f.name for f in tmp_path.iterdir()} == expected
