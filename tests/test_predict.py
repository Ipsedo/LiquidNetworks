from pathlib import Path
from unittest.mock import MagicMock

import pytest
import torch as th

from liquid_networks import predict
from liquid_networks.data import DatasetNames
from liquid_networks.networks import ActivationFunction, TaskType
from liquid_networks.options import EvalOptions, ModelOptions


def _write_household_csv(path: Path, nb_rows: int) -> None:
    header = (
        "Date;Time;Global_active_power;Global_reactive_power;Voltage;Global_intensity;"
        "Sub_metering_1;Sub_metering_2;Sub_metering_3"
    )
    rows = [f"16/12/2006;00:{r:02d}:00;{r}.0;0.1;240.0;4.0;1.0;1.0;6.0" for r in range(nb_rows)]
    path.write_text("\n".join([header, *rows]), encoding="utf-8")


def test_predict_is_reproducible_under_a_seed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    mlflow = MagicMock()
    monkeypatch.setattr(predict, "mlflow", mlflow)

    model_options = ModelOptions(
        neuron_number=4,
        unfolding_steps=2,
        activation_function=ActivationFunction.TANH,
        task_type=TaskType.POSITIVE_REGRESSION,
        model_parameters={"input_size": "6", "output_size": "1"},
        cuda=False,
    )
    th.save(model_options.get_model().state_dict(), tmp_path / "ltc_0.pt")
    _write_household_csv(tmp_path / "power.txt", 9)

    for seed in (1, 1, 2):
        predict.predict_main(
            model_options,
            EvalOptions(
                seed=seed,
                model_path=str(tmp_path / "ltc_0.pt"),
                output_folder=str(tmp_path / "out"),
                run_name="test",
                dataset_name=DatasetNames.HOUSEHOLD_POWER,
                dataset_parameters={"sequence_length": "4"},
                dataset_path=str(tmp_path / "power.txt"),
                batch_size=2,
                workers=0,
            ),
        )

    first, same_seed, other_seed = (
        call.args[0]["eval_loss"] for call in mlflow.log_metrics.call_args_list
    )
    assert same_seed == first
    assert other_seed != first
