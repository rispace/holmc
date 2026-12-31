"""Compare the primary costs of completed paper runs with the archived tables."""

import argparse
import csv
import json
from pathlib import Path

CASES = ("linear", "air", "logistic", "wisconsin", "image")
DOCS = Path(__file__).resolve().parent


def read(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def costs(row):
    return tuple(row[name] for name in ("step", "iteration", "gradients", "rounds"))


def reference(case):
    if case == "image":
        for row in read(DOCS / "image-costs.csv"):
            yield ("image", row["run"], row["measure"], "0.01", row["order"]), costs(row)
        return
    for row in read(DOCS / "regression-costs.csv"):
        synthetic = row["data"] == "synthetic"
        if (row["model"] if synthetic else row["data"]) != case:
            continue
        target = f"d{row['d']}-b{int(float(row['L_over_m']))}" if synthetic else case
        metric = "W2" if row["model"] == "linear" else "sliced"
        yield (target, "grid", metric, row["tolerance"], row["order"]), costs(row)


def compare(folder):
    if json.loads((folder / "run.json").read_text())["profile"] != "paper":
        raise ValueError(f"{folder} needs a paper-profile run for comparison.")
    actual = {}
    for row in read(folder / "costs.csv"):
        if row["friction"] in ("", "1"):
            key = tuple(row[k] for k in ("target", "run", "metric", "tolerance", "order"))
            if key in actual:
                raise ValueError(f"Duplicate result for {key}")
            actual[key] = costs(row)
    expected = dict(reference(folder.name))
    errors = 0
    for key, values in expected.items():
        if actual.get(key) != values:
            errors += 1
            print(key, "expected", values, "observed", actual.get(key))
    print(folder.name, f"{len(expected) - errors}/{len(expected)} primary costs match")
    return errors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Parent of the result directories")
    parser.add_argument("--case", choices=CASES, help="Check only one experiment")
    options = parser.parse_args()
    cases = [options.case] if options.case else CASES
    try:
        differences = sum(compare(options.out / case) for case in cases)
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    return int(differences > 0)


if __name__ == "__main__":
    raise SystemExit(main())
