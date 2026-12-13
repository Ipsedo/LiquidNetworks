from dataclasses import dataclass
from os import makedirs
from os.path import exists, isdir
from typing import Callable

import mlflow
import torch as th
from torch.utils.data import DataLoader
from tqdm import tqdm

from .data import AbstractDataset
from .networks import AbstractLiquidRecurrent
from .networks.losses import LossFunctionType
from .networks.task_metrics import AbstractTaskMetric
from .options import EvalOptions, ModelOptions


@dataclass(frozen=True)
class Evaluation:
    loss: float
    task: dict[str, float]


def model_predict_on_dataset[T](
    ltc: AbstractLiquidRecurrent[T],
    valid_dataset: AbstractDataset[T],
    batch_size: int,
    device: th.device,
    loss_fn: LossFunctionType,
    task_metric: AbstractTaskMetric,
    dataloader_workers: int,
    callback_batch_iter: Callable[[int, int], None] | None = None,
    prediction_output_folder: str | None = None,
) -> Evaluation:
    # pylint: disable=too-many-locals
    with th.no_grad():
        ltc.eval()

        pred_register = valid_dataset.get_prediction_register()

        valid_dataloader = DataLoader(
            valid_dataset,
            batch_size=batch_size,
            num_workers=dataloader_workers,
            collate_fn=valid_dataset.collate_fn,
        )

        valid_loss = 0.0
        nb_valid_examples = 0

        for i, batch in enumerate(valid_dataloader):
            batch = valid_dataset.to_device(batch, device)

            pred = ltc(batch.input, batch.delta_t)
            valid_loss += loss_fn(pred, batch.target, "sum").item()
            task_metric.add(pred, batch.target)

            if callback_batch_iter is not None:
                callback_batch_iter(i, len(valid_dataset))

            if prediction_output_folder is not None:
                pred_register.register_batch(i * batch_size, pred)

            nb_valid_examples += batch.target.size(0)

        ltc.train()

        if prediction_output_folder is not None:
            pred_register.to_file(prediction_output_folder)

        return Evaluation(valid_loss / nb_valid_examples, task_metric.results())


def predict_main(model_options: ModelOptions, eval_options: EvalOptions) -> None:
    if not exists(eval_options.output_folder):
        makedirs(eval_options.output_folder)
    elif not isdir(eval_options.output_folder):
        raise NotADirectoryError(eval_options.output_folder)

    device = model_options.get_device()

    with mlflow.start_run(run_name=eval_options.run_name):

        mlflow.log_params({**dict(model_options), **dict(eval_options)})

        print(f"Will load '{eval_options.dataset_name}' dataset.")

        dataset = eval_options.get_dataset()

        print("train data count:", len(dataset))

        assert dataset.task_type == model_options.task_type

        ltc = model_options.get_model()
        task_factory = model_options.get_task_factory()
        loss_fn = task_factory.get_loss_function()

        ltc.to(device=device)
        ltc.load_state_dict(th.load(eval_options.model_path, map_location=device))

        print("Nb parameters:", ltc.count_parameters())

        tqdm_bar = tqdm(total=len(dataset))
        tqdm_bar.set_description("Evaluate")

        def _callback(_: int, __: int) -> None:
            tqdm_bar.update(eval_options.batch_size)

        evaluation = model_predict_on_dataset(
            ltc,
            dataset,
            eval_options.batch_size,
            device,
            loss_fn,
            task_factory.get_task_metric(),
            eval_options.workers,
            _callback,
            eval_options.output_folder,
        )

        eval_metrics = {
            "eval_loss": evaluation.loss,
            **{f"eval_{name}": value for name, value in evaluation.task.items()},
        }

        tqdm_bar.write(f"Eval metrics = {eval_metrics}")
        mlflow.log_metrics(eval_metrics)
