#!/usr/bin/env python3
"""Figures for a finished `physika probe.phyk` run.

Reads results/probe.pt ([one query, 4 directions, σ along a line, orbit
frames, σ grid]) and writes
  figs/06_orbit.gif         36 new views around the scene (never seen in
                            training)
  figs/06_orbit_frames.png  every third frame of that orbit
  figs/07_shape.png         the learned density: top and front projections of σ
                            on the 48³ grid, and σ along the vertical line
                            x = y = 0
  figs/08_view101_arc.png   10 new views on an arc around held-out view 101,
                            next to the real view 101 and the model re-rendered
                            at exactly that pose
  figs/08_view101_arc.gif   the same arc, played back and forth

Usage:  python3 -I plot_probe.py [probe file]
"""
import os
import sys

import numpy as np
import torch
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
PROBE = sys.argv[1] if len(sys.argv) > 1 else os.path.join(
    ROOT, "results", "probe.pt")
ARC = os.path.join(os.path.dirname(PROBE), "probe_arc.pt")
RAYS = os.path.join(ROOT, "data", "tiny_lego", "rays.pt")
FIGS = os.path.join(ROOT, "figs")
SURFACE, INK, INK2, RULE = "#fcfcfb", "#0b0b0b", "#52514e", "#c9c8c3"
SERIES = "#2a78d6"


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
    q0, q4, qz, frames, volume = [
        t.cpu().numpy()
        for t in torch.load(PROBE, map_location="cpu", weights_only=True)
    ]
    frames = frames.reshape(len(frames), 100, 100, 3).clip(0, 1)
    σ = volume[..., 3]  # [z, y, x]
    os.makedirs(FIGS, exist_ok=True)

    # orbit: animated GIF (3× nearest-neighbour upscale) and a contact sheet
    big = [
        Image.fromarray((f * 255).astype(np.uint8)).resize(
            (300, 300), Image.Resampling.NEAREST) for f in frames
    ]
    big[0].save(os.path.join(FIGS, "06_orbit.gif"),
                save_all=True,
                append_images=big[1:],
                duration=100,
                loop=0)
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.5))
    for ax, k in zip(axes.flat, range(0, 36, 3)):
        ax.imshow(frames[k])
        ax.axis("off")
        ax.set_title(f"azimuth {10 * k}°", fontsize=8, color=INK2)
    fig.suptitle(
        "New views rendered by probe.phyk at 30° elevation "
        "(no training image was taken from these poses)",
        x=0.01,
        ha="left",
        fontsize=10)
    fig.tight_layout(h_pad=1.4)
    fig.savefig(os.path.join(FIGS, "06_orbit_frames.png"), dpi=130)
    plt.close(fig)

    # shape: max σ along z (top view) and along y (front view),
    # and the vertical profile
    ext = [-1.2, 1.2, -1.2, 1.2]
    vmax = np.percentile(σ, 99.5)
    fig, axes = plt.subplots(1,
                             3,
                             figsize=(11, 3.8),
                             gridspec_kw={"width_ratios": [1, 1, 1.15]})
    for ax, img, lab, (xl, yl) in [
        (axes[0], σ.max(0), "top view: max σ over z", ("x", "y")),
        (axes[1], σ.max(1), "front view: max σ over y", ("x", "z"))
    ]:
        im = ax.imshow(img,
                       origin="lower",
                       extent=ext,
                       cmap="Blues",
                       vmin=0,
                       vmax=vmax)
        ax.set_title(lab, fontsize=9, color=INK2)
        ax.set_xlabel(xl)
        ax.set_ylabel(yl)
    fig.colorbar(im, ax=axes[:2], shrink=0.8, label="σ (density)")
    z = 0.05 * np.arange(49) - 1.2
    ax = axes[2]
    ax.plot(z, qz[0, :, 3], color=SERIES, lw=2)
    ax.set_xlabel("z  (on the line x = y = 0)")
    ax.set_ylabel("σ")
    ax.set_title("σ along the vertical axis", fontsize=9, color=INK2)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=RULE, lw=0.5)
    fig.suptitle(
        "The learned shape: density σ queried on a 48³ grid over [-1.2, 1.2]³",
        x=0.01,
        ha="left",
        fontsize=10)
    fig.savefig(os.path.join(FIGS, "07_shape.png"),
                dpi=130,
                bbox_inches="tight")
    plt.close(fig)

    occ = σ > 0.1 * vmax
    zz, yy, xx = [np.linspace(-1.2, 1.2, 48)[i] for i in np.nonzero(occ)]
    print("F(x=(0,0,0), d=(0,0,-1)) = r g b σ:", np.round(q0.reshape(-1), 3))
    print("same point from 4 sides (r g b σ):",
          *[np.round(r, 3) for r in q4.reshape(4, 4)],
          sep="\n  ")
    print(f"grid points with σ > {0.1 * vmax:.2f} (10% of the 99.5th "
          f"percentile): {occ.mean():.1%}; "
          f"they span x [{xx.min():+.2f}, {xx.max():+.2f}], "
          f"y [{yy.min():+.2f}, {yy.max():+.2f}], "
          f"z [{zz.min():+.2f}, {zz.max():+.2f}]")
    print(
        "wrote figs/06_orbit.gif, figs/06_orbit_frames.png, figs/07_shape.png")
    if os.path.exists(ARC):
        plot_arc(plt)


def plot_arc(plt):
    arc, exact, θ, φ, ρ = torch.load(ARC,
                                     map_location="cpu",
                                     weights_only=True)
    arc = arc.cpu().numpy().reshape(10, 100, 100, 3).clip(0, 1)
    exact = exact.cpu().numpy().reshape(100, 100, 3).clip(0, 1)
    real = torch.load(RAYS, map_location="cpu",
                      weights_only=True)[5][1].numpy().reshape(100, 100, 3)
    psnr = -10 * np.log10(np.mean((exact - real)**2))
    θd, φd = np.degrees(float(θ)), np.degrees(float(φ))
    fig, axes = plt.subplots(2, 6, figsize=(11, 4.6))
    tiles = [(real, "view 101: real photo"),
             (exact, f"same pose, NeRF: {psnr:.1f} dB")]
    tiles += [(arc[k], f"azimuth {5 * k - 22.5:+.1f}°") for k in range(10)]
    for ax, (img, lab) in zip(axes.flat, tiles):
        ax.imshow(img)
        ax.set_xticks([])
        ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(False)
        ax.set_title(lab, fontsize=8, color=INK2)
    fig.suptitle(
        f"Arc around held-out view 101 (camera at azimuth {θd:.1f}°, "
        f"elevation {φd:.1f}°, distance {float(ρ):.2f}): "
        f"azimuth offsets −22.5° … +22.5°",
        x=0.01,
        ha="left",
        fontsize=10)
    fig.tight_layout(h_pad=1.4)
    fig.savefig(os.path.join(FIGS, "08_view101_arc.png"), dpi=130)
    plt.close(fig)
    seq = list(range(10)) + list(range(8, 0, -1))
    big = [
        Image.fromarray((arc[k] * 255).astype(np.uint8)).resize(
            (300, 300), Image.Resampling.NEAREST) for k in seq
    ]
    big[0].save(os.path.join(FIGS, "08_view101_arc.gif"),
                save_all=True,
                append_images=big[1:],
                duration=120,
                loop=0)
    print(f"view 101 camera: azimuth {θd:.1f}°, elevation {φd:.1f}°, "
          f"distance {float(ρ):.3f}; "
          f"re-rendered at that pose: {psnr:.2f} dB against the real photo")
    print("wrote figs/08_view101_arc.png, figs/08_view101_arc.gif")


if __name__ == "__main__":
    main()
