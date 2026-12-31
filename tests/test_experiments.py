import csv

import numpy as np
import pytest

from holmc.experiments._common import dataset
from holmc.experiments.classification import SlicedDistance
from holmc.experiments.cli import main


def test_missing_or_bad_input(tmp_path):
    with pytest.raises(FileNotFoundError, match="download"):
        dataset("air", tmp_path)
    path = tmp_path / "air.zip"
    path.write_bytes(b"wrong file")
    with pytest.raises(ValueError, match="checksum"):
        dataset("air", tmp_path, download=True)
    assert path.read_bytes() == b"wrong file"


def test_empirical_quantile_matching():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(4, 32, 3))
    positions = rng.normal(size=(8, 3))
    score = SlicedDistance(ref, 8, 5, seed=91)
    a = np.sort(positions @ score.directions, axis=0)
    b = np.sort(ref[:2].reshape(-1, 3) @ score.directions, axis=0)
    assert score(positions) == pytest.approx(np.mean((a.repeat(8, axis=0) - b) ** 2) ** 0.5)


def test_quick_cli(tmp_path):
    pytest.importorskip("matplotlib")
    pytest.importorskip("arviz_stats")
    pytest.importorskip("PIL")
    main(["synthetic", "--out", str(tmp_path)])
    for case in ("linear", "logistic"):
        folder = tmp_path / case
        with (folder / "summary.csv").open() as f:
            rows = list(csv.DictReader(f))
        assert {row["order"] for row in rows} == set("1234")
        with np.load(folder / "curves.npz") as curves:
            for r in rows:
                assert np.isfinite(curves[r["curve"]]).all()
        assert next(folder.glob("*.pdf")).read_bytes().startswith(b"%PDF")
    with pytest.raises(SystemExit):
        main(["linear", "--out", str(tmp_path)])
