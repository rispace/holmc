"""Command-line interface for the numerical experiments."""

import argparse
import json
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

NAMES = ("linear", "air", "logistic", "wisconsin", "image")


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Compare Langevin orders 1–4. Quick runs are software checks only."
    )
    parser.add_argument("case", choices=(*NAMES, "synthetic", "all", "plot"))
    parser.add_argument(
        "--profile",
        choices=["quick", "paper"],
        default="quick",
        help="Use paper only for the full computational study.",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("paper-runs"),
        help="Parent directory for a new run or an existing plot input.",
    )
    parser.add_argument("--data", type=Path, default=Path("paper-runs/data"))
    parser.add_argument(
        "--download",
        action="store_true",
        help="Fetch missing public files and check their hashes.",
    )
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be positive.")
    try:
        release = version("holmc")
    except PackageNotFoundError:
        release = "source"
    for var in (
        "VECLIB_MAXIMUM_THREADS",
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
    ):
        os.environ[var] = "1"
    try:
        import numpy as np
        import scipy

        from ._common import DATA, dataset
        from .plots import render

        if args.case == "plot":
            cases = [
                args.out / name for name in NAMES if (args.out / name / "summary.csv").exists()
            ]
            if not cases:
                parser.error("No completed experiments found under --out.")
            for folder in cases:
                render(folder)
            return
        import arviz_stats  # noqa: F401

        from . import classification, gaussian, imaging

        cases = (
            NAMES
            if args.case == "all"
            else (("linear", "logistic") if args.case == "synthetic" else (args.case,))
        )
        for case in cases:
            if (args.out / case).exists():
                parser.error(
                    f"{args.out / case} already exists. Choose a new --out to keep the previous run."
                )
        inputs = {
            case: dataset(case, args.data, args.download) if case in DATA else None
            for case in cases
        }
        for case in cases:
            directory = args.out / case
            directory.mkdir(parents=True)
            module = {
                "linear": gaussian,
                "air": gaussian,
                "logistic": classification,
                "wisconsin": classification,
                "image": imaging,
            }[case]
            metadata = {
                "case": case,
                "profile": args.profile,
                "workers": args.workers,
                "python": sys.version.split()[0],
                "numpy": np.__version__,
                "scipy": scipy.__version__,
                "holmc": release,
                "arviz_stats": version("arviz-stats"),
                "matplotlib": version("matplotlib"),
                "pillow": version("pillow"),
                "seed": 20261230 if case == "image" else 20261208,
                "source_sha256": DATA[case][2] if case in DATA else None,
            }
            (directory / "run.json").write_text(json.dumps(metadata, indent=2) + "\n")
            print(f"{case} ({args.profile}) -> {directory}", flush=True)
            module.run(directory, inputs[case], args.profile == "paper", args.workers)
            render(directory)
    except ImportError as exc:
        parser.error(f"Install holmc[experiments] before running experiments. {exc}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
