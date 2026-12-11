import argparse

from ltc_run import load_run, window


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", help="MLflow run name or run id")
    parser.add_argument("--at", type=int, required=True, help="step of the break")
    parser.add_argument("--half-width", type=int, default=1000, help="window width in steps")
    args = parser.parse_args()
    run = load_run(args.run)
    w = args.half_width
    print(f"{run.name}: windows of {w} steps before / after step {args.at}")
    print(f"{'metric':<20} {'before':>24} {'after':>24} {'delta/sd':>9}")
    for key in sorted(run.metrics):
        before = window(run.metrics[key], args.at - w, args.at)
        after = window(run.metrics[key], args.at, args.at + w)

        def fmt(stats: dict[str, float | int | None]) -> str:
            if stats["mean"] is None:
                return "-"
            sd = "-" if stats["sd"] is None else f"{stats['sd']:.3g}"
            return f"{stats['mean']:.5g} ± {sd} (n={stats['n']})"

        shift = "-"
        if before["mean"] is not None and after["mean"] is not None and before["sd"]:
            shift = f"{(float(after['mean']) - float(before['mean'])) / float(before['sd']):+.2f}"
        print(f"{key:<20} {fmt(before):>24} {fmt(after):>24} {shift:>9}")


if __name__ == "__main__":
    main()
