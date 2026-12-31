"""Reproducible input selection, error records and per-trajectory costs."""

import csv
import json
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen

import numpy as np

SEED = 20261208
STEPS = (0.025, 0.05, 0.1, 0.2, 0.4, 0.8)
DIMENSIONS = (16, 32, 64, 128, 256, 512)
DATA = {
    "air": (
        "air.zip",
        "https://archive.ics.uci.edu/static/public/360/air+quality.zip",
        "d4a64013fb385288a8a48d9d193ca7079b2e1bbddf6f8d458feb8c08ab2b8a2a",
    ),
    "wisconsin": (
        "wdbc.zip",
        "https://archive.ics.uci.edu/static/public/17/breast+cancer+wisconsin+diagnostic.zip",
        "bc154869ef13f753f9e2b5a17e248cfe1ba4b6721db7c4da9f4880e40b05d3af",
    ),
    "image": (
        "camera.png",
        "https://raw.githubusercontent.com/scikit-image/scikit-image/v0.26.0/src/skimage/data/camera.png",
        "b0793d2adda0fa6ae899c03989482bff9a42d3d5690fc7e3648f2795d730c23a",
    ),
}


def dataset(name, folder, download=False):
    """Read a local copy or fetch once by explicit request. Never replace a user's file."""
    filename, url, checksum = DATA[name]
    path = Path(folder) / filename
    if path.is_file():
        content = path.read_bytes()
    elif download:
        with urlopen(url, timeout=60) as response:
            content = response.read(10_000_000)
    else:
        raise FileNotFoundError(f"Missing {path}. Supply the original file or use --download.")
    if sha256(content).hexdigest() != checksum:
        raise ValueError(f"Unexpected checksum for {filename}. Check the source at {url}.")
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        with path.open("xb") as f:
            f.write(content)
    return path


def crossing(grid, errors, tolerance, *, bias=None):
    """Sustained crossing. Sampled errors require at least three remaining checkpoints."""
    if not np.isfinite(errors).all():
        raise ArithmeticError("Nonfinite error curve")
    if bias is not None and (not np.isfinite(bias) or bias > tolerance):
        return None
    hits = np.flatnonzero(np.maximum.accumulate(np.asarray(errors)[::-1])[::-1] <= tolerance)
    if len(hits) < (3 if bias is None else 1):
        return None
    return int(grid[hits[0]])


def table(path, records):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


class Measurements:
    def __init__(self, out):
        self.out = out
        self.rows = []
        self.curves = {}
        self.reference = {}

    def add(
        self, key, p, h, grid, errors, tol, *, bias=None, gamma=1, metric="sliced", run="grid"
    ):
        """Store a measured curve once, with one row per tolerance."""
        index = f"{key}_{run}_{metric}_{p}_{h}_{gamma}"
        self.curves[index] = np.column_stack((grid, errors))
        for threshold in np.atleast_1d(tol):
            k = crossing(grid, errors, threshold, bias=bias)
            self.rows.append(
                {
                    "target": key,
                    "run": run,
                    "metric": metric,
                    "tolerance": float(threshold),
                    "order": p,
                    "friction": gamma if p > 1 else None,
                    "step": h,
                    "iteration": k,
                    "gradients": None if k is None else k * (1, 1, 2, 4)[p - 1],
                    "rounds": None if k is None else k * (1, 1, 1, 2)[p - 1],
                    "bias": bias,
                    "final_error": errors[-1],
                    "horizon": int(grid[-1]),
                    "curve": index,
                }
            )

    def save(self):
        best = {}
        for row in self.rows:
            key = tuple(
                row[k] for k in ("target", "run", "metric", "tolerance", "order", "friction")
            )
            ranking = (
                row["iteration"] if row["iteration"] is not None else np.inf,
                row["step"],
            )
            if key not in best or ranking < best[key][0]:
                best[key] = (ranking, row)
        costs = []
        for _, row in best.values():
            entry = {
                k: v
                for k, v in row.items()
                if k not in ("bias", "curve", "final_error", "horizon")
            }
            if row["iteration"] is None:
                entry["step"] = None
            costs.append(entry)
        table(self.out / "summary.csv", self.rows)
        table(self.out / "costs.csv", costs)
        np.savez_compressed(self.out / "curves.npz", **self.curves)
        (self.out / "reference.json").write_text(
            json.dumps(self.reference, indent=2, allow_nan=False) + "\n"
        )
