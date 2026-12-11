import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "analyze-run" / "scripts"))

# pylint: disable=wrong-import-position
from ltc_run import (  # noqa: E402
    Run,
    at_step,
    code_diff,
    knowledge_dir,
    load_run,
    params_diff,
    run_context,
    values,
)

DEFAULT_COLUMNS = "loss_smoothed,valid_loss,grad_norm"


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.5g}"


def analysis_state(run: Run) -> str:
    kdir = knowledge_dir(run)
    if kdir is None:
        return "no run folder"
    analysis = kdir / "analysis.md"
    if not analysis.exists():
        return f"{kdir.name}: no analysis.md"
    stale = analysis.stat().st_mtime < run.last_time.timestamp()
    return f"{kdir.name}: analysis.md {'older than last metric' if stale else 'up to date'}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", help="MLflow run names or ids, reference first")
    parser.add_argument("--step", type=int, help="grid of the equal-step table")
    parser.add_argument("--half-width", type=int, default=200, help="window around each step")
    parser.add_argument("--columns", default=DEFAULT_COLUMNS)
    args = parser.parse_args()
    runs = [load_run(r) for r in args.runs]
    contexts = [run_context(r) for r in runs]
    columns = args.columns.split(",")

    print("## runs")
    for run, context in zip(runs, contexts):
        hours = max((run.last_time - run.launch).total_seconds() / 3600, 1e-9)
        commit = context["estimated_effective_commit"]
        print(
            f"- {run.name} `{run.run_id}` {run.status}, last step {run.last_step}, "
            f"{run.last_step / hours:.0f} steps/h, effective commit "
            f"{commit['hash'] if commit else '?'} ({context['commit_source']}); "
            f"{analysis_state(run)}"
        )

    print("## differences between consecutive runs")
    for (a, ca), (b, cb) in zip(zip(runs, contexts), zip(runs[1:], contexts[1:])):
        print(f"### {a.name} → {b.name}")
        for key, (va, vb) in params_diff(a, b).items():
            if key not in ("run_name", "output_folder"):
                print(f"- param {key}: {va} → {vb}")
        ea, eb = ca["estimated_effective_commit"], cb["estimated_effective_commit"]
        if ea and eb and ea["hash"] != eb["hash"]:
            for path, n in code_diff(ea["hash"], eb["hash"]).items():
                print(f"- code {path}: {n} changed lines excluding comments")
        missing = set(a.metrics) ^ set(b.metrics)
        if missing:
            print(f"- metrics present in only one run: {sorted(missing)}")

    print("## at equal step (window ±half-width)")
    last = min(r.last_step for r in runs)
    step = args.step or max(last // 10, 1)
    for key in columns:
        print(f"### {key}")
        print("step".rjust(10) + "".join(r.name[:16].rjust(18) for r in runs))
        for s in range(step, last + 1, step):
            row = [at_step(r.metrics.get(key, []), s, args.half_width) for r in runs]
            print(str(s).rjust(10) + "".join(fmt(v).rjust(18) for v in row))

    print("## extremes")
    for key in columns:
        cells = []
        for run in runs:
            vals = values(run.metrics.get(key, []))
            cells.append(f"{run.name}: min {fmt(min(vals, default=None))}")
        print(f"- {key}: " + ", ".join(cells))


if __name__ == "__main__":
    main()
