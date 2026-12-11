import argparse
import socket
from datetime import datetime
from pathlib import Path
from typing import Any

from ltc_run import (
    KNOWLEDGE_RUNS,
    REPO,
    SOURCE_PATHS,
    Run,
    git,
    knowledge_dir,
    load_run,
    run_context,
    slug,
)

UNKNOWN = "unknown"


def describe(commit: dict[str, Any] | None) -> str:
    return f"`{commit['hash']}` — {commit['subject']}" if commit else UNKNOWN


def launch_diff(run: Run, folder: Path) -> str:
    if not run.running:
        return f"{UNKNOWN} (identity recorded after the run ended)"
    if not git("status", "--porcelain", "--", *SOURCE_PATHS):
        return "none (clean tree, run in progress)"
    (folder / "launch.patch").write_text(git("diff", "HEAD", "--", *SOURCE_PATHS) + "\n")
    stamp = datetime.now().isoformat(sep=" ", timespec="seconds")
    return f"uncommitted — `launch.patch` captured {stamp}, run in progress"


def create(run: Run, host: str, imported: bool) -> Path:
    context = run_context(run)
    stamp = run.launch.strftime("%Y-%m-%d-%H-%M-%S")
    folder = KNOWLEDGE_RUNS / f"{stamp}_{slug(host)}_{slug(run.name)}"
    folder.mkdir(parents=True)
    candidates = [c for c in context["commits_during_run"] if c["maybe_run_code"]]
    output_folder = run.params.get("output_folder", UNKNOWN)
    rows = [
        ("mlflow run", f"`{run.run_id}` (experiment `{run.experiment}`)"),
        ("machine", host),
        ("launch", run.launch.isoformat(sep=" ", timespec="seconds")),
        (
            "commit at launch",
            f"{describe(context['commit_at_launch'])} ({context['commit_source']})",
        ),
        ("commits ≤ 90 min after", ", ".join(f"`{c['hash']}`" for c in candidates) or "none"),
        ("diff at launch", UNKNOWN if imported else launch_diff(run, folder)),
        ("raw data", f"`{output_folder}` on {host}"),
    ]
    lines = [f"# {run.name}", "", "| | |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    lines += ["", "## Established facts", "", ""]
    (folder / "run.md").write_text("\n".join(lines))
    return folder


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="MLflow run name or run id")
    parser.add_argument("--host", help="machine that launched the run, when not this one")
    args = parser.parse_args()
    run = load_run(args.run)
    host = args.host or socket.gethostname()
    folder = knowledge_dir(run) or create(run, host, imported=args.host is not None)
    print(folder.relative_to(REPO))


if __name__ == "__main__":
    main()
