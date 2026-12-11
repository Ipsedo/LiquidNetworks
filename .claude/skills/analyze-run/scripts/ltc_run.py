import math
import re
import statistics
import subprocess
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Final

from mlflow.tracking import MlflowClient

REPO: Final[Path] = Path(__file__).resolve().parents[4]
KNOWLEDGE_RUNS: Final[Path] = REPO / ".claude" / "knowledge" / "runs"
SOURCE_PATHS: Final[tuple[str, ...]] = ("src", "pyproject.toml")
GIT_COMMIT_TAG: Final[str] = "mlflow.source.git.commit"
EFFECTIVE_WINDOW: Final[timedelta] = timedelta(minutes=90)


@dataclass(frozen=True)
class Point:
    step: int
    value: float
    time: datetime


@dataclass(frozen=True)
class Run:
    run_id: str
    name: str
    experiment: str
    status: str
    launch: datetime
    end: datetime | None
    params: dict[str, str]
    tags: dict[str, str]
    metrics: dict[str, list[Point]]

    @property
    def running(self) -> bool:
        return self.status == "RUNNING"

    @property
    def last_time(self) -> datetime:
        times = [p.time for points in self.metrics.values() for p in points]
        return max(times, default=self.end or self.launch)

    @property
    def last_step(self) -> int:
        return max((p.step for points in self.metrics.values() for p in points), default=0)


def _to_datetime(millis: int) -> datetime:
    return datetime.fromtimestamp(millis / 1000, tz=timezone.utc).astimezone()


def _resolve_id(client: MlflowClient, ref: str) -> str:
    experiment_ids = [e.experiment_id for e in client.search_experiments()]
    escaped = ref.replace("'", "\\'")
    found = client.search_runs(experiment_ids, filter_string=f"tags.mlflow.runName = '{escaped}'")
    if len(found) == 1:
        return str(found[0].info.run_id)
    if len(found) > 1:
        ids = ", ".join(f"{r.info.run_id} ({r.info.status})" for r in found)
        raise SystemExit(f"run name '{ref}' is ambiguous, pass a run id: {ids}")
    if re.fullmatch(r"[0-9a-f]{32}", ref):
        return ref
    raise SystemExit(f"no MLflow run named '{ref}'")


def load_run(ref: str, client: MlflowClient | None = None) -> Run:
    client = client or MlflowClient()
    mlflow_run = client.get_run(_resolve_id(client, ref))
    info, data = mlflow_run.info, mlflow_run.data
    metrics = {
        key: sorted(
            (
                Point(m.step, m.value, _to_datetime(m.timestamp))
                for m in client.get_metric_history(info.run_id, key)
            ),
            key=lambda p: (p.step, p.time),
        )
        for key in data.metrics
    }
    return Run(
        run_id=info.run_id,
        name=info.run_name or info.run_id,
        experiment=client.get_experiment(info.experiment_id).name,
        status=info.status,
        launch=_to_datetime(info.start_time),
        end=_to_datetime(info.end_time) if info.end_time else None,
        params=dict(data.params),
        tags=dict(data.tags),
        metrics=metrics,
    )


def git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=REPO, check=True, capture_output=True, text=True
    ).stdout.strip()


def describe_commit(commit: str) -> dict[str, Any]:
    out = git("show", "-s", "--format=%h%x09%cI%x09%s", commit)
    short, date, subject = out.split("\t", 2)
    return {"hash": short, "date": date, "subject": subject}


def commit_at(moment: datetime) -> dict[str, Any] | None:
    commit = git("rev-list", "-1", f"--before={moment.isoformat()}", "HEAD")
    return describe_commit(commit) if commit else None


def commits_between(start: datetime, end: datetime) -> list[dict[str, Any]]:
    out = git(
        "log",
        "--reverse",
        f"--after={start.isoformat()}",
        f"--before={end.isoformat()}",
        "--format=%H",
        "HEAD",
    )
    return [describe_commit(c) for c in out.splitlines()]


def run_context(run: Run) -> dict[str, Any]:
    tagged = run.tags.get(GIT_COMMIT_TAG)
    at_launch = describe_commit(tagged) if tagged else commit_at(run.launch)
    during = commits_between(run.launch, run.last_time)
    for c in during:
        c["maybe_run_code"] = datetime.fromisoformat(c["date"]) - run.launch <= EFFECTIVE_WINDOW
    candidates = [c for c in during if c["maybe_run_code"]]
    return {
        "commit_source": "mlflow tag" if tagged else "git log at launch date",
        "commit_at_launch": at_launch,
        "commits_during_run": during,
        "estimated_effective_commit": candidates[-1] if candidates else at_launch,
    }


def _is_noise(line: str) -> bool:
    body = line[1:].strip()
    return not body or body.startswith("#")


def code_diff(from_commit: str, to_commit: str) -> dict[str, int]:
    out = git("diff", "-w", "--unified=0", from_commit, to_commit, "--", *SOURCE_PATHS)
    changed: dict[str, int] = {}
    current = ""
    for line in out.splitlines():
        if line.startswith("--- "):
            current = "" if line == "--- /dev/null" else line[6:]
            continue
        if line.startswith("+++ "):
            current = current if line == "+++ /dev/null" else line[6:]
            continue
        if line[:1] in "+-" and not _is_noise(line):
            changed[current] = changed.get(current, 0) + 1
    return changed


def params_diff(a: Run, b: Run) -> dict[str, tuple[str | None, str | None]]:
    keys = sorted(set(a.params) | set(b.params))
    return {
        k: (a.params.get(k), b.params.get(k)) for k in keys if a.params.get(k) != b.params.get(k)
    }


def values(points: list[Point]) -> list[float]:
    return [p.value for p in points if math.isfinite(p.value)]


def window(points: list[Point], start: int, end: int) -> dict[str, float | int | None]:
    vals = values([p for p in points if start <= p.step < end])
    return {
        "n": len(vals),
        "mean": statistics.fmean(vals) if vals else None,
        "sd": statistics.stdev(vals) if len(vals) > 1 else None,
    }


def at_step(points: list[Point], step: int, half_width: int) -> float | None:
    mean = window(points, step - half_width, step + half_width + 1)["mean"]
    return float(mean) if mean is not None else None


def knowledge_dir(run: Run) -> Path | None:
    for note in sorted(KNOWLEDGE_RUNS.glob("*/run.md")):
        if run.run_id in note.read_text():
            return note.parent
    return None


def slug(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", name).strip("-") or "run"
