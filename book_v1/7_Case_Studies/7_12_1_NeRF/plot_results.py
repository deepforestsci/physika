#!/usr/bin/env python3
"""Figures for a finished `physika nerf.phyk` run.

Reads results/nerf_tiny_lego.pt ([loss history, rendered test views]) and the
ground-truth test views in data/tiny_lego/rays.pt, then writes
  figs/04_training.png    training loss (Eq. 6) per Adam step
  figs/05_test_views.png  ground truth vs NeRF render for the 6 held-out views

Usage:  python3 -I plot_results.py [results file]
"""
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    ROOT, "results", "nerf_tiny_lego.pt")
RAYS = os.path.join(ROOT, "data", "tiny_lego", "rays.pt")
FIGS = os.path.join(ROOT, "figs")
H = W = 100

SURFACE, INK, INK2, RULE = "#fcfcfb", "#0b0b0b", "#52514e", "#c9c8c3"
SERIES = "#2a78d6"


def psnr(a, b):
    return -10.0 * np.log10(np.mean((a - b)**2))


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "text.color": INK,
        "axes.labelcolor": INK2,
        "xtick.color": INK2,
        "ytick.color": INK2,
        "axes.edgecolor": RULE,
        "font.size": 9
    })

    hist, views = torch.load(RESULT, map_location="cpu", weights_only=True)
    hist = hist.numpy()
    gt = torch.load(RAYS, map_location="cpu", weights_only=True)[5]
    pred = views.numpy().reshape(len(views), H, W, 3).clip(0, 1)
    gt = gt.numpy().reshape(len(gt), H, W, 3)
    scores = [psnr(p, g) for p, g in zip(pred, gt)]
    os.makedirs(FIGS, exist_ok=True)

    # training curve: raw loss faint, 50-step moving average solid
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    steps = np.arange(1, len(hist) + 1)
    ax.plot(steps, hist, color=SERIES, lw=0.8, alpha=0.25)
    k = min(50, len(hist))
    avg = np.convolve(hist, np.ones(k) / k, mode="valid")
    ax.plot(steps[k - 1:], avg, color=SERIES, lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("Adam step")
    ax.set_ylabel("loss  MSE_coarse + MSE_fine")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=RULE, lw=0.5, alpha=0.6)
    ax.set_title(
        f"Training loss (Eq. 6), {k}-step moving average; "
        f"final ≈ {avg[-1]:.4f} "
        f"(≈ {-10 * np.log10(avg[-1] / 2):.1f} dB per network)",
        loc="left",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "04_training.png"), dpi=130)
    plt.close(fig)

    # test views: ground truth (top) vs render (bottom)
    n = len(pred)
    fig, axes = plt.subplots(2, n, figsize=(1.9 * n, 4.4))
    for v in range(n):
        for r, (img, lab) in enumerate([(gt[v], "ground truth"),
                                        (pred[v], f"NeRF  {scores[v]:.1f} dB")
                                        ]):
            axes[r, v].imshow(img)
            axes[r, v].axis("off")
            axes[r, v].set_title(f"view {100 + v}: {lab}" if r == 0 else lab,
                                 fontsize=8,
                                 color=INK2)
    fig.suptitle(f"Held-out test views, mean PSNR {np.mean(scores):.2f} dB",
                 x=0.01,
                 ha="left",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "05_test_views.png"), dpi=130)
    plt.close(fig)

    print(f"steps {len(hist)}, final loss (50-step avg) {avg[-1]:.5f}")
    print("test PSNR per view:", " ".join(f"{s:.2f}" for s in scores),
          f"| mean {np.mean(scores):.2f} dB")


if __name__ == "__main__":
    main()
