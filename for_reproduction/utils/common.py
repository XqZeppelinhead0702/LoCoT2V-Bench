"""Shared paths, paper ordering and output formats."""
import json
from pathlib import Path
from functools import lru_cache

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
MODELS = dict(
    zip(
        "freenoise mevg freelong ditctrl storyadapter causvid fifo_diffusion skyreels_v2 vlogger vgot sana_video longlive longsana longcat_video sora2 seedance1_5_pro kling3_0".split(),
        "FreeNoise|MEVG|FreeLong|DiTCtrl|StoryAdapter|CausVid|FIFO-Diffusion|SkyReels-V2|Vlogger|VGoT|SANA-Video|LongLive|LongSANA|LongCat-Video|Sora2|Seedance 1.5-Pro|Kling 3.0".split(
            "|"
        ),
        strict=True,
    )
)
GROUPS = {
    "Daily Life": "food local_culture minivlog pets sports street technology".split(),
    "Nature": "human_nature landscape marine natural_phenomena space wildlife".split(),
    "Virtual": "animation film game sci_fi soap_opera".split(),
}
DIMS = ["PQ", "TVA", "TQ", "HERD", "DQ"]
COMP = ["Semantic", "Structural", "Control", "Overall"]
COLORS = ["#56aba9", "#4978ac", "#ed9978", "#efc45d", "#9484bd", "#b7d885", "#cf6683"]


@lru_cache(None)
def read(path):
    return json.loads((DATA / path).read_text(encoding="utf-8"))


def export(name, frame):
    folder = OUT / ("tables" if name.startswith("table") else "statistics")
    folder.mkdir(parents=True, exist_ok=True)
    frame.to_csv(folder / (name + ".csv"), float_format="%.2f")
    if name.startswith("table"):
        (folder / (name + ".tex")).write_text(
            frame.to_latex(float_format="%.2f", escape=True), encoding="utf-8"
        )


def save(fig, name):
    folder = OUT / "figures"
    folder.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(folder / f"{name}.{ext}", bbox_inches="tight", dpi=220)
    plt.close(fig)


def bars(name, frame, ylabel, width=11):
    export(name, frame)
    fig, ax = plt.subplots(figsize=(width, 4.8))
    frame.plot.bar(ax=ax, rot=0, width=0.83, color=COLORS)
    for group in ax.containers:
        ax.bar_label(group, fmt="%.2f", padding=2, fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_ylim(0, frame.max().max() * 1.18)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1), ncol=4, frameon=False)
    save(fig, name)


def heatmap(name, frame):
    export(name, frame)
    fig, ax = plt.subplots(figsize=(7.4, 4.8))
    im = ax.imshow(frame, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(range(len(frame.columns)), frame.columns)
    ax.set_yticks(range(len(frame)), frame.index)
    for (i, j), x in np.ndenumerate(frame.values):
        ax.text(
            j, i, f"{x:.2f}", ha="center", va="center", color="white" if abs(x) > 0.65 else "black"
        )
    fig.colorbar(im, ax=ax)
    save(fig, name)
