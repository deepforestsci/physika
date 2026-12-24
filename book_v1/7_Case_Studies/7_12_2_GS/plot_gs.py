#!/usr/bin/env python3
"""Figures for a finished `physika gs.phyk` run.

Reads results/gs_tiny_lego.pt ([loss per step, test renders before /
after, PSNR before / after]) and the ground-truth test views in
data/gs_views.pt, then writes
  figs/09_gs_training.png    L1 training loss per Adam step
  figs/10_gs_test_views.png  ground truth | Gaussians at the start | Gaussians
                             trained
and, if results/gs_orbit.pt (from `physika gs_orbit.phyk`) exists,
  figs/11_gs_orbit.gif       36 new views around the scene

Usage:  python plot_gs.py [results file]
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
RESULT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    ROOT, "results", "gs_tiny_lego.pt")
VIEWS = os.path.join(ROOT, "data", "gs_views.pt")
ORBIT = os.path.join(ROOT, "results", "gs_orbit.pt")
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

    hist, views0, views, _, _ = torch.load(RESULT,
                                           map_location="cpu",
                                           weights_only=True)
    hist = hist.numpy()
    n = len(views)

    def img(t):
        return t.numpy().reshape(n, H, W, 3).clip(0, 1)

    gt = img(torch.load(VIEWS, map_location="cpu", weights_only=True)[5])
    rows: list = [("ground truth", gt, None)]
    for lab, v in [("Gaussians, start", img(views0)),
                   (f"Gaussians, {len(hist)} steps", img(views))]:
        rows.append((lab, v, [psnr(p, g) for p, g in zip(v, gt)]))
    os.makedirs(FIGS, exist_ok=True)

    # training curve: raw loss faint, 50-step moving average solid
    fig, ax = plt.subplots(figsize=(7.5, 3.4))
    steps = np.arange(1, len(hist) + 1)
    ax.plot(steps, hist, color=SERIES, lw=0.8, alpha=0.25)
    k = min(50, len(hist))
    avg = np.convolve(hist, np.ones(k) / k, mode="valid")
    ax.plot(steps[k - 1:], avg, color=SERIES, lw=2)
    ax.set_yscale("log")
    ax.set_xlabel("Adam step (one random training view each)")
    ax.set_ylabel("L1 loss")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=RULE, lw=0.5, alpha=0.6)
    ax.set_title(
        f"Gaussian splatting training loss, {k}-step moving average; "
        f"final ≈ {avg[-1]:.4f}",
        loc="left",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "09_gs_training.png"), dpi=130)
    plt.close(fig)

    # test views: one row per method
    fig, axes = plt.subplots(len(rows), n, figsize=(1.9 * n, 2.15 * len(rows)))
    for r, (lab, ims, sc) in enumerate(rows):
        for v in range(n):
            axes[r, v].imshow(ims[v])
            axes[r, v].axis("off")
            title = f"view {100 + v}" if sc is None else f"{sc[v]:.1f} dB"
            axes[r, v].set_title(title, fontsize=8, color=INK2)
        mean = "" if sc is None else f"  (mean {np.mean(sc):.2f} dB)"
        axes[r, 0].text(-0.08,
                        0.5,
                        lab + mean,
                        transform=axes[r, 0].transAxes,
                        rotation=90,
                        ha="right",
                        va="center",
                        fontsize=8,
                        color=INK)
    fig.suptitle(
        "Held-out test views: ground truth and Gaussian splatting "
        "before / after training",
        x=0.01,
        ha="left",
        fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIGS, "10_gs_test_views.png"), dpi=130)
    plt.close(fig)

    print(f"steps {len(hist)}, final L1 (50-step avg) {avg[-1]:.5f}")
    for lab, _, sc in rows[1:]:
        print(f"{lab:22s}", " ".join(f"{s:.2f}" for s in sc),
              f"| mean {np.mean(sc):.2f} dB")
    if os.path.exists(ORBIT):
        plot_orbit()


def big(f, side=300):
    """one 100 × 100 frame -> a side × side PIL image (nearest neighbour)"""
    return Image.fromarray((f * 255).astype(np.uint8)).resize(
        (side, side), Image.Resampling.NEAREST)


def plot_orbit():
    frames = torch.load(ORBIT, map_location="cpu",
                        weights_only=True)[0].numpy()
    frames = frames.reshape(len(frames), H, W, 3).clip(0, 1)
    gif = [big(f) for f in frames]
    gif[0].save(os.path.join(FIGS, "11_gs_orbit.gif"),
                save_all=True,
                append_images=gif[1:],
                duration=100,
                loop=0)
    print(f"wrote figs/11_gs_orbit.gif ({len(frames)} frames)")


if __name__ == "__main__":
    main()
