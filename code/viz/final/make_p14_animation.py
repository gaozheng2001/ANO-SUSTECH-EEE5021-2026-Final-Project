#!/usr/bin/env python3
"""P14 animation: sweep a=5..45, left best-t90 curve, right best lambda(x).

Run from ``code/``:
    python main.py viz final-anim

Needs the optional ``imageio-ffmpeg`` package (for an H.264 mp4) and Pillow.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from core.paths import PROJECT_ROOT as ROOT, FINAL_FIG_DIR

DATA = ROOT / "data"
FIGS = FINAL_FIG_DIR
TMP = ROOT / "temp" / "tmp" / "p14_anim_frames"

BLUE = "#2563eb"
ORANGE = "#ea580c"
GRAY = "#64748b"
LIGHTGRAY = "#cbd5e1"
SLATE = "#475569"
INK = "#1e293b"


def lam_profile(a, b, k, ph, x):
    I = (np.cos(ph) - np.cos(2 * np.pi * k + ph)) / (2 * np.pi * k)
    return (a - b * I) + b * np.sin(2 * np.pi * k * x + ph)


def style():
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 14,
            "axes.titlesize": 15.5,
            "axes.labelsize": 14.5,
            "xtick.labelsize": 12.5,
            "ytick.labelsize": 12.5,
            "axes.edgecolor": SLATE,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.unicode_minus": False,
            "figure.dpi": 200,
        }
    )


def draw(frame, rows, x):
    a = float(rows[frame]["value"])
    b, k, ph = (float(v) for v in rows[frame]["best_x"])
    t = float(rows[frame]["best_f"])
    aa = np.array([r["value"] for r in rows], float)
    tt = np.array([r["best_f"] for r in rows], float)
    lam = lam_profile(a, b, k, ph, x)

    fig = plt.figure(figsize=(8.6, 3.3), facecolor="white")
    axL = fig.add_axes([0.095, 0.205, 0.435, 0.67])
    axR = fig.add_axes([0.635, 0.205, 0.345, 0.67])

    # left: full curve in gray; scanned prefix in blue
    axL.plot(aa, tt, "-", color=LIGHTGRAY, lw=2.0, zorder=1)
    axL.scatter(aa, tt, s=15, color=LIGHTGRAY, zorder=2)
    axL.plot(aa[: frame + 1], tt[: frame + 1], "-o", color=BLUE, lw=2.4,
             markersize=4.5, zorder=3)
    axL.axvline(a, color=ORANGE, lw=1.5, ls="--", zorder=2)
    axL.plot([a], [t], "o", markersize=9.5, color=ORANGE,
             markeredgecolor="white", markeredgewidth=1.4, zorder=6)
    axL.text(0.97, 0.96, f"$a={a:.0f}$\n$t_{{90}}^*={t:.3f}$ s",
             transform=axL.transAxes, ha="right", va="top", fontsize=14.5,
             color=INK,
             bbox=dict(facecolor="white", edgecolor="none", alpha=0.88, pad=1.5))
    axL.set_xlim(4.4, 45.6)
    axL.set_ylim(0.07, 0.19)
    axL.set_xticks([5, 15, 25, 35, 45])
    axL.set_yticks([0.08, 0.10, 0.12, 0.14, 0.16, 0.18])
    axL.set_xlabel("$a$ (mean reaction rate)")
    axL.set_ylabel("best $t_{90}$ (s)")
    axL.set_title("Best $t_{90}$ vs $a$", loc="left", pad=5)
    axL.grid(alpha=0.25)
    for s in ("top", "right"):
        axL.spines[s].set_visible(False)

    # right: current best lambda profile; fixed y range 0..50
    axR.plot(x, lam, color=ORANGE, lw=2.3, zorder=3)
    axR.fill_between(x, 0, lam, color=ORANGE, alpha=0.12, zorder=1)
    axR.set_xlim(0, 1)
    axR.set_ylim(0, 50)
    axR.set_xticks([0, 0.5, 1])
    axR.set_xticklabels(["0", "0.5", "1"])
    axR.set_yticks([0, 10, 20, 30, 40, 50])
    axR.set_xlabel("$x$ (inlet → actuator)")
    axR.set_ylabel("$\\lambda(x)$")
    axR.set_title("Best $\\lambda(x)$ at current $a$", loc="left", pad=5)
    axR.grid(alpha=0.20)
    for s in ("top", "right"):
        axR.spines[s].set_visible(False)

    fig.savefig(TMP / f"frame-{frame:03d}.png", dpi=200, facecolor="white")
    plt.close(fig)


def main(argv=None):
    rows = sorted(json.loads((DATA / "sweeps" / "a-scan" / "index.json").read_text())["rows"],
                  key=lambda r: r["value"])
    assert len(rows) == 41 and rows[0]["value"] == 5 and rows[-1]["value"] == 45
    if TMP.exists():
        shutil.rmtree(TMP)
    TMP.mkdir(parents=True)
    FIGS.mkdir(exist_ok=True)
    x = np.linspace(0, 1, 601)
    style()
    for i in range(len(rows)):
        draw(i, rows, x)
        if i in (0, 20, 40):
            print("frame", i, "a=", rows[i]["value"], flush=True)
    # poster: a=25 (minimum t90)
    poster = TMP / "frame-020.png"
    shutil.copyfile(poster, FIGS / "fig_p14_animation_poster.png")
    shutil.copyfile(poster, TMP / "poster.png")

    # preview GIF (half resolution to keep it light)
    frames = [Image.open(TMP / f"frame-{i:03d}.png").convert("RGB").resize((860, 330), Image.LANCZOS)
              for i in range(len(rows))]
    frames[0].save(
        FIGS / "fig_p14_animation.gif",
        save_all=True,
        append_images=frames[1:],
        duration=83,
        loop=0,
        optimize=False,
    )

    # mp4 with a short hold at the end before looping
    import imageio_ffmpeg

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-framerate", "12",
        "-i", str(TMP / "frame-%03d.png"),
        "-vf", "tpad=stop_mode=clone:stop_duration=0.25",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-movflags", "+faststart", "-r", "24", str(FIGS / "fig_p14_animation.mp4"),
    ]
    subprocess.run(cmd, check=True)
    print("saved", FIGS / "fig_p14_animation.mp4")
    print("saved", FIGS / "fig_p14_animation_poster.png")
    print("saved", FIGS / "fig_p14_animation.gif")
    shutil.rmtree(TMP, ignore_errors=True)
    return 0


if __name__ == "__main__":
    main()
