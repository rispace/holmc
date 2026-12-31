"""Regenerate the six figures directly from saved measurements."""

import csv
import json

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator, NullLocator


def line(ax, p, x, y):
    i = p - 1
    ax.plot(
        x,
        y,
        color=("#476278", "#cb591d", "#008378", "#68449f")[i],
        marker="os^D"[i],
        ls=("-", "--", "-.", "-")[i],
        lw=1.5,
        ms=4,
        mfc="white",
        markevery=max(1, len(x) // 10),
        label=("ULA", "KLMC", "HOLMC 3", "HOLMC 4")[i],
    )


def panels(titles):
    fig = Figure(figsize=(3.85 * len(titles), 3.4), layout="constrained")
    axes = fig.subplots(1, len(titles))
    for ax, title in zip(axes, titles):
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
        ax.grid(True, color="#e0e5e9", lw=0.6)
        ax.set_axisbelow(True)
        ax.spines[["top", "right"]].set_visible(False)
    return fig, axes


def save(fig, folder, name, quick, legend=True):
    if legend:
        fig.legend(
            *fig.axes[0].get_legend_handles_labels(),
            loc="outside lower center",
            ncol=4,
            frameon=False,
            fontsize=9,
        )
    if quick:
        fig.suptitle("Quick run · software check only", color="#97400d", fontsize=10)
    fig.savefig(folder / (name + ".pdf"), bbox_inches="tight", pad_inches=0.06)


def dimension(folder, rows, quick):
    ds = sorted({int(r["target"][1:].split("-")[0]) for r in rows})
    d0 = 128 if 128 in ds else max(ds)
    fig, axes = panels(
        ["Iterations, $L/m=4$", "Iterations, $L/m=16$", f"Bias, $d={d0}$, $L/m=4$"]
    )
    for p in range(1, 5):
        sub = [r for r in rows if int(r["order"]) == p and float(r["tolerance"]) == 0.1]
        for ax, b in zip(axes, (4, 16)):
            hits = [
                min(
                    (
                        int(r["iteration"])
                        for r in sub
                        if r["target"] == f"d{d}-b{b}" and r["iteration"]
                    ),
                    default=np.nan,
                )
                for d in ds
            ]
            line(ax, p, ds, hits)
            ax.set(
                xscale="log",
                yscale="log",
                xlabel="Dimension",
                ylabel="First sustained iteration",
            )
            ax.set_xticks(ds, labels=list(map(str, ds)))
            ax.xaxis.set_minor_locator(NullLocator())
        data = sorted(
            (float(r["step"]), float(r["bias"])) for r in sub if r["target"] == f"d{d0}-b4"
        )
        line(axes[2], p, *zip(*data))
    ax = axes[2]
    ax.set(xscale="log", yscale="log", xlabel="Step size", ylabel="Stationary $W_2$")
    ax.set_xticks([0.025, 0.1, 0.4, 0.8], labels=[".025", ".1", ".4", ".8"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.axhline(0.1, color="#364355", lw=1, ls=":")
    save(fig, folder, "linear-dimension", quick)


def posterior(folder, curves, quick):
    fig = Figure(figsize=(9, 2.75), layout="constrained")
    for ax, key, title in zip(
        fig.subplots(1, 4),
        ["clean", "noisy", "mean", "sd"],
        ["Original", "Observation", "Posterior mean", "Posterior SD"],
    ):
        kw = {"cmap": "magma"} if key == "sd" else {"cmap": "gray", "vmin": 0, "vmax": 1}
        im = ax.imshow(curves[key].reshape(64, 64), **kw)
        ax.set_title(title, fontsize=11)
        ax.set_axis_off()
    fig.colorbar(im, ax=ax, shrink=0.68)
    save(fig, folder, "image-posterior", quick, legend=False)


def render(folder):
    """Read a result directory and replace only its corresponding PDF figures."""
    with (folder / "summary.csv").open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["friction"] in ("", "1")]
    diag = json.loads((folder / "reference.json").read_text())
    quick = json.loads((folder / "run.json").read_text())["profile"] == "quick"
    case = folder.name
    if case == "linear":
        return dimension(folder, rows, quick)
    with np.load(folder / "curves.npz") as curves:
        if case == "image":
            posterior(folder, curves, quick)
            titles = ["Image projections, step 0.8", "Worst edge, step 0.8"]
            name = "image-errors"
        elif case == "air":
            titles = ["Air Quality, step 0.8", "Late iterations at step 0.8"]
            name = "air-iterations"
        elif case == "wisconsin":
            titles = ["Wisconsin, step 0.4", "Wisconsin, step 0.8"]
            name = "wisconsin"
        else:
            d = 16 if quick else 128
            titles = [f"Logistic, $d={d}$, $L/m={b}$" for b in (4, 16)]
            name = "logistic-synthetic"
        fig, axes = panels(titles)
        for i, ax in enumerate(axes):
            target = f"d{d}-b{(4, 16)[i]}" if case == "logistic" else case
            metric = (
                "W2" if case == "air" else ("max_edge" if case == "image" and i else "sliced")
            )
            h = 0.4 if case == "wisconsin" and i == 0 else 0.8
            run = "followup" if case == "image" else "grid"
            tol = {"air": 0.001, "logistic": 0.1, "wisconsin": 0.02, "image": 0.01}[case]
            for row in rows:
                if (
                    row["target"] == target
                    and row["metric"] == metric
                    and row["run"] == run
                    and float(row["step"]) == h
                    and float(row["tolerance"]) == tol
                ):
                    x, y = curves[row["curve"]].T
                    line(ax, int(row["order"]), x, y)
            ax.set(
                xlabel="Iteration",
                ylabel={
                    "W2": "Position $W_2$",
                    "sliced": "Sliced $W_2$",
                    "max_edge": "Maximum edge $W_2$",
                }[metric],
                yscale="log",
            )
            ax.axhline(tol, ls=":", lw=1, color="#364355")
            ax.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
            if case == "air":
                if i:
                    ax.set(xlim=(500, 2353), ylim=(8e-5, 0.009))
                else:
                    ax.set(xscale="log", xlim=(1, 2400), ylim=(8e-5, 4))
            if case == "wisconsin":
                ax.axhspan(diag[case]["p05"], diag[case]["p95"], color="#d9e0e7", lw=0)
            if case == "image":
                lo, _, hi = np.array(diag[str(diag["chains"])])[:, i]
                ax.axhspan(lo, hi, color="#d9e0e7", lw=0)
        save(fig, folder, name, quick)
