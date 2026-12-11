import sys
from pathlib import Path

import mlflow
import pytest
from mlflow.tracking import MlflowClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

# pylint: disable=wrong-import-position
import analyze_run  # noqa: E402
import ltc_run  # noqa: E402
import run_identity  # noqa: E402


@pytest.fixture(name="client")
def fixture_client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MlflowClient:
    uri = f"sqlite:///{tmp_path / 'mlflow.db'}"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", uri)
    monkeypatch.setattr(ltc_run, "KNOWLEDGE_RUNS", tmp_path / "runs")
    monkeypatch.setattr(run_identity, "KNOWLEDGE_RUNS", tmp_path / "runs")
    mlflow.set_tracking_uri(uri)
    for name, valid in (("ref", [1.0, 0.8, 0.7]), ("overfit", [1.0, 0.6, 0.9])):
        with mlflow.start_run(run_name=name):
            mlflow.log_params({"learning_rate": 0.01 if name == "ref" else 0.001})
            for step in range(300):
                mlflow.log_metric("loss_smoothed", 1.0 / (1 + step), step=step)
                mlflow.log_metric("grad_norm", 10.0 if step == 150 else 0.5, step=step)
            for i, value in enumerate(valid):
                mlflow.log_metric("valid_loss", value, step=100 * i)
    return MlflowClient(uri)


def test_load_by_name(client: MlflowClient) -> None:
    run = ltc_run.load_run("ref", client)
    assert run.name == "ref"
    assert run.last_step == 299
    assert [p.step for p in run.metrics["valid_loss"]] == [0, 100, 200]
    assert ltc_run.load_run(run.run_id, client).run_id == run.run_id


def test_unknown_run(client: MlflowClient) -> None:
    with pytest.raises(SystemExit):
        ltc_run.load_run("missing", client)


def test_window_and_at_step(client: MlflowClient) -> None:
    points = ltc_run.load_run("ref", client).metrics["grad_norm"]
    stats = ltc_run.window(points, 100, 200)
    assert stats["n"] == 100
    assert ltc_run.at_step(points, 50, 10) == pytest.approx(0.5)


def test_signals(client: MlflowClient) -> None:
    ref = analyze_run.signals(ltc_run.load_run("ref", client))
    overfit = analyze_run.signals(ltc_run.load_run("overfit", client))
    assert any("grad_norm" in s for s in ref)
    assert not any("overfitting" in s for s in ref)
    assert any("overfitting" in s for s in overfit)


def test_params_diff(client: MlflowClient) -> None:
    diff = ltc_run.params_diff(ltc_run.load_run("ref", client), ltc_run.load_run("overfit", client))
    assert diff == {"learning_rate": ("0.01", "0.001")}


def test_identity_is_idempotent(client: MlflowClient) -> None:
    run = ltc_run.load_run("ref", client)
    folder = run_identity.create(run, "host", imported=True)
    assert run.run_id in (folder / "run.md").read_text()
    assert ltc_run.knowledge_dir(run) == folder
