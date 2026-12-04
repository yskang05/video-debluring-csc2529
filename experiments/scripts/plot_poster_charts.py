"""Poster versions of the RQ1/RQ2 charts with poster-sized fonts (same data and colours as the team's figures).

Usage (repo root): python experiments/scripts/plot_poster_charts.py
Reads experiments/tables/c192_sweep_run_means.csv (192-crop sweep, masked metrics, 3 seeds per config).
Writes experiments/poster/{modality_psnr,modality_ssim,temporal_psnr}.png, sized to be placed at
4.5 x 3.6 in (bars) and 5.45 x 3.6 in (line) on the 24 x 36 in poster, so 1 pt in the figure = 1 pt printed.
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt

TABLE = "experiments/tables/c192_sweep_run_means.csv"
OUT = "experiments/poster"
BLUR_PSNR, BLUR_SSIM = 28.61, 0.8916  # blurred input, masked, v2 test
# (variant id, poster label, colour) in the poster's bar order
VARIANTS: list[tuple[str, str, str]] = [("rgb", "RGB", "#237ce0"), ("rgbd", "RGB-D", "#00b893"),
                                        ("rgb_kinfilm", "RGB-K", "#f4712f"), ("rgbd_kinfilm", "RGB-K-D", "#f2a400")]
AX_LEFT, AX_RIGHT, AX_BOTTOM, AX_TOP, FIG_H = 1.0, 0.12, 0.42, 0.42, 3.6


def make_axes(width: float) -> tuple[plt.Figure, plt.Axes]:
    """Figure of the given width with an axes box at fixed inch margins (identical across charts)."""
    fig = plt.figure(figsize=(width, FIG_H), dpi=300)
    ax = fig.add_axes((AX_LEFT / width, AX_BOTTOM / FIG_H, 1 - (AX_LEFT + AX_RIGHT) / width,
                       1 - (AX_BOTTOM + AX_TOP) / FIG_H))
    return fig, ax


plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 15, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.edgecolor": "#555", "xtick.color": "#333",
                     "ytick.color": "#333"})


def bar_chart(df: pd.DataFrame, col: str, ylabel: str, title: str, blur: float, ylim: tuple[float, float],
              fmt: str, path: str, width: float = 4.5) -> None:
    """Mean ± std (over seeds) per modality at 5 input frames, with the blurred input as a dashed line."""
    d = df[df.in_len == 5].groupby("variant")[col].agg(["mean", "std"])
    fig, ax = make_axes(width)
    for i, (v, lab, c) in enumerate(VARIANTS):
        m, s = d.loc[v, "mean"], d.loc[v, "std"]
        ax.bar(i, m - ylim[0], bottom=ylim[0], width=0.66, color=matplotlib.colors.to_rgba(c, 0.45), edgecolor=c, lw=2)
        ax.errorbar(i, m, yerr=s, color=c, capsize=6, lw=2, capthick=2)
        ax.text(i, m + (ylim[1] - ylim[0]) * 0.02, format(m, fmt), ha="center", va="bottom", fontsize=14,
                fontweight="bold", color="#222")
    ax.axhline(blur, ls="--", color="#222", lw=1.6)
    ax.text(len(VARIANTS) - 0.45, blur + (ylim[1] - ylim[0]) * 0.015, f"blurred input {format(blur, fmt)}",
            ha="right", va="bottom", fontsize=12.5, color="#222")
    ax.set_xticks(range(len(VARIANTS)), [lab for _, lab, _ in VARIANTS], fontsize=14.5)
    ax.set_ylim(*ylim)
    ax.set_ylabel(ylabel, fontsize=15)
    ax.set_title(title, fontsize=17, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.3)
    fig.savefig(path, transparent=False, facecolor="white")
    plt.close(fig)


def line_chart(df: pd.DataFrame, path: str, width: float = 5.45) -> None:
    """PSNR vs number of input frames (3/5/7) per modality, mean ± std over seeds; one-row legend inside the top."""
    fig, ax = make_axes(width)
    for v, lab, c in [VARIANTS[i] for i in (3, 1, 2, 0)]:  # legend top-down = line order
        d = df[df.variant == v].groupby("in_len")["psnr_masked"].agg(["mean", "std"])
        ax.errorbar(d.index, d["mean"], yerr=d["std"], color=c, lw=2.6, marker="o", ms=8, mec="white", mew=1.5,
                    capsize=5, capthick=2, label=lab)
    ax.set_xticks([3, 5, 7], ["3 frames", "5 frames", "7 frames"], fontsize=14.5)
    ax.set_xlim(2.55, 7.45)
    ax.set_ylim(31.1, 33.85)
    ax.set_ylabel("PSNR (dB) ↑", fontsize=15)
    ax.set_title("PSNR vs number of input frames", fontsize=17, fontweight="bold", pad=8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(frameon=False, fontsize=13, loc="upper center", ncol=4, handlelength=1.0, columnspacing=0.8,
              handletextpad=0.35, borderaxespad=0.15)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


def main() -> None:
    """Write the three poster charts."""
    os.makedirs(OUT, exist_ok=True)
    df = pd.read_csv(TABLE)
    bar_chart(df, "psnr_masked", "PSNR (dB) ↑", "PSNR by input modality", BLUR_PSNR, (28.0, 33.7), ".2f",
              f"{OUT}/modality_psnr.png")
    bar_chart(df, "ssim_masked", "SSIM ↑", "SSIM by input modality", BLUR_SSIM, (0.88, 0.945), ".4f",
              f"{OUT}/modality_ssim.png")
    line_chart(df, f"{OUT}/temporal_psnr.png")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
