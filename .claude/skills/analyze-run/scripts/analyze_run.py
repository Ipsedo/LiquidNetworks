import argparse
import json
import statistics
from typing import Any

from ltc_run import (
    Run,
    code_diff,
    knowledge_dir,
    load_run,
    params_diff,
    run_context,
    values,
    window,
)

SLICES = 10


def metric_summary(run: Run, key: str) -> dict[str, Any]:
    points = run.metrics[key]
    finite = [p for p in points if p.value == p.value and abs(p.value) != float("inf")]
    summary: dict[str, Any] = {
        "n": len(points),
        "non_finite": len(points) - len(finite),
        "first": (points[0].step, points[0].value) if points else None,
        "last": (points[-1].step, points[-1].value) if points else None,
    }
    if finite:
        low = min(finite, key=lambda p: p.value)
        high = max(finite, key=lambda p: p.value)
        summary["min"] = (low.step, low.value)
        summary["max"] = (high.step, high.value)
    last = run.last_step + 1
    edges = [last * i // SLICES for i in range(SLICES + 1)]
    summary["slices"] = [
        {"from": a, "to": b, **window(points, a, b)} for a, b in zip(edges, edges[1:])
    ]
    return summary


def signals(run: Run) -> list[str]:
    found: list[str] = []
    for key, points in run.metrics.items():
        bad = [p.step for p in points if not abs(p.value) < float("inf")]
        if bad:
            found.append(f"{key}: {len(bad)} non-finite values, first at step {bad[0]}")
    grad = values(run.metrics.get("grad_norm", []))
    if len(grad) > 10:
        median = statistics.median(grad)
        mad = statistics.median(abs(g - median) for g in grad) or 1e-12
        spikes = sum(1 for g in grad if g > median + 10 * mad)
        if spikes:
            found.append(f"grad_norm: {spikes} spikes above median + 10 MAD")
    valid = run.metrics.get("valid_loss", [])
    train = run.metrics.get("loss_smoothed", [])
    if len(valid) >= 3 and train:
        best = min(valid, key=lambda p: p.value)
        last = valid[-1]
        if last.step > best.step and last.value > 1.05 * best.value:
            train_best = window(train, best.step - 1, best.step + 1)["mean"]
            train_last = train[-1].value
            if train_best is not None and train_last < float(train_best):
                found.append(
                    f"overfitting lead: valid_loss min {best.value:.4g} @ {best.step}, "
                    f"last {last.value:.4g} @ {last.step} while loss_smoothed kept falling"
                )
    return found


def analyse(ref: str, prev: str | None) -> dict[str, Any]:
    run = load_run(ref)
    context = run_context(run)
    hours = max((run.last_time - run.launch).total_seconds() / 3600, 1e-9)
    kdir = knowledge_dir(run)
    report: dict[str, Any] = {
        "run": {
            "id": run.run_id,
            "name": run.name,
            "experiment": run.experiment,
            "status": run.status,
            "launch": run.launch.isoformat(timespec="seconds"),
            "last_metric": run.last_time.isoformat(timespec="seconds"),
            "last_step": run.last_step,
            "steps_per_hour": round(run.last_step / hours),
            "knowledge_dir": str(kdir) if kdir else None,
        },
        "params": run.params,
        "code": context,
        "metrics": {key: metric_summary(run, key) for key in sorted(run.metrics)},
        "signals": signals(run),
    }
    if prev is not None:
        previous = load_run(prev)
        before = run_context(previous)["estimated_effective_commit"]
        after = context["estimated_effective_commit"]
        report["vs_previous"] = {
            "run": previous.name,
            "params_diff": params_diff(previous, run),
            "code_diff_lines_excluding_comments": (
                code_diff(before["hash"], after["hash"]) if before and after else None
            ),
            "commits": [before, after],
        }
    return report


def print_text(report: dict[str, Any]) -> None:
    for section in ("run", "params", "code"):
        print(f"## {section}")
        print(json.dumps(report[section], indent=1, default=str))
    for key, summary in report["metrics"].items():
        print(f"## metric {key}")
        print({k: v for k, v in summary.items() if k != "slices"})
        for s in summary["slices"]:
            mean = "-" if s["mean"] is None else f"{s['mean']:.5g}"
            sd = "-" if s["sd"] is None else f"{s['sd']:.3g}"
            print(f"  [{s['from']:>8}, {s['to']:>8}) n={s['n']:<6} mean={mean:<12} sd={sd}")
    print("## signals")
    for line in report["signals"] or ["none"]:
        print(f"- {line}")
    if "vs_previous" in report:
        print("## vs previous")
        print(json.dumps(report["vs_previous"], indent=1, default=str))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="MLflow run name or run id")
    parser.add_argument("--prev", help="reference run name or id")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    report = analyse(args.run, args.prev)
    if args.json:
        print(json.dumps(report, indent=1, default=str))
    else:
        print_text(report)


if __name__ == "__main__":
    main()
