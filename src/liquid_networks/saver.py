from pathlib import Path

import torch as th
from torch import nn


class ModelSaver:
    def __init__(
        self,
        prefix_name: str,
        output_folder: str | Path,
        module: nn.Module,
        optim: th.optim.Optimizer,
        save_every: int,
    ) -> None:
        self.__prefix = prefix_name

        self.__output_folder = Path(output_folder)

        self.__module = module
        self.__optim = optim

        self.__save_every = save_every

        self.__global_counter = 0

    def __save(self, step: int) -> None:
        self.__output_folder.mkdir(parents=True, exist_ok=True)

        th.save(
            self.__module.state_dict(),
            self.__output_folder / f"{self.__prefix}_{step}.pt",
        )

        th.save(
            self.__optim.state_dict(),
            self.__output_folder / f"{self.__prefix}_{step}_optim.pt",
        )

    def tick_save(self) -> None:
        if self.__global_counter % self.__save_every == 0:
            self.__save(self.__global_counter)

        self.__global_counter += 1

    def save_last(self) -> None:
        last_step = self.__global_counter - 1

        if last_step >= 0 and last_step % self.__save_every != 0:
            self.__save(last_step)
