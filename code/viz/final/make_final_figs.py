#!/usr/bin/env python3
"""Slide-specific figures for the final presentation.

Only presentation-friendly plots are generated here (large fonts, few labels);
all numbers come from the archived data under ``data/`` or from the demo JSON.

Run from ``code/``:
    python main.py viz final-figs
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from matplotlib import ticker as mticker

from core.paths import PROJECT_ROOT as ROOT, FINAL_FIG_DIR

DATA = ROOT / "data"
DEMO = ROOT / "report" / "midterm2" / "demo" / "demo_data.json"
DEMO_FRAME = ROOT / "report" / "midterm2" / "assets" / "demo_frame_t050.png"
OUT = FINAL_FIG_DIR

BLUE = "#2563eb"
ORANGE = "#ea580c"
GRAY = "#64748b"
LIGHTGRAY = "#94a3b8"
SLATE = "#475569"
INK = "#1e293b"
RED = "#dc2626"
GREEN = "#16a34a"


def _style(font_size=14):
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": font_size,
            "axes.titlesize": font_size + 1,
            "axes.labelsize": font_size,
            "xtick.labelsize": font_size - 1,
            "ytick.labelsize": font_size - 1,
            "legend.fontsize": font_size - 2,
            "axes.edgecolor": SLATE,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "axes.unicode_minus": False,
            "figure.dpi": 110,
        }
    )


def _load(name):
    with open(DATA / name, encoding="utf-8") as fh:
        return json.load(fh)


def _vals_by(rows, key, value_key="best_f", wanted=None):
    out = {}
    for r in rows:
        k = r[key]
        if wanted is not None and k not in wanted:
            continue
        out.setdefault(k, []).append(float(r[value_key]))
    return out


def _save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.savefig(p, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[fig] {p}")


# ---------------------------------------------------------------- P2
def fig_p2_reactor():
    """Two catalyst loadings + the actual closed-loop decay from the demo."""
    _style(11)
    with open(DEMO, encoding="utf-8") as fh:
        demo = json.load(fh)
    cases = {c["key"]: c for c in demo["cases"]}
    frame = Image.open(DEMO_FRAME).convert("RGB")
    # Crop only the two particle-bed reactors from the demo frame: no GUI text,
    # no bottom curve, no readouts.  Both crops keep the inlet, catalyst/inert
    # particles, and the outlet actuator.
    tube_crops = {
        "uniform": frame.crop((110, 282, 765, 391)),
        "optimal": frame.crop((845, 282, 1500, 391)),
    }

    fig = plt.figure(figsize=(7.2, 3.45))

    for k, (key, title) in enumerate(
        [
            ("uniform", "Uniform loading (same amount)"),
            ("optimal", "Optimal loading (peak near outlet)"),
        ]
    ):
        ax = fig.add_axes([0.07 if k == 0 else 0.54, 0.715, 0.43, 0.147])
        ax.imshow(np.asarray(tube_crops[key]))
        ax.set_axis_off()
        ax.set_title(title, loc="left", fontsize=11.2,
                     color=ORANGE if key == "uniform" else BLUE, pad=4)

    ax = fig.add_axes([0.125, 0.19, 0.855, 0.44])
    styles = {
        "uniform": (ORANGE, "-", "uniform"),
        "optimal": (BLUE, "-", "optimal (peaked)"),
    }
    for key, (color, ls, label) in styles.items():
        c = cases[key]
        t = np.asarray(c["nu_t"], float)
        ratio = np.asarray(c["nu"], float) / float(c["nu0"])
        ax.plot(t, ratio, color=color, ls=ls, lw=2.2, label=label)
        ax.plot(
            [c["t90"]],
            [0.1],
            marker="o",
            markersize=8.5,
            color=color,
            markeredgecolor="white",
            markeredgewidth=1.1,
            zorder=5,
        )
    ax.axhline(0.1, color=SLATE, ls="--", lw=1.1)
    ax.text(0.298, 0.115, "10% threshold", ha="right", va="bottom", fontsize=9.0, color=SLATE)
    ax.annotate(
        r"$t_{90}=0.245\,$s",
        xy=(0.245, 0.1),
        xytext=(0.185, 0.31),
        fontsize=10.0,
        color=ORANGE,
        ha="left",
        arrowprops=dict(arrowstyle="-", color=ORANGE, lw=1.0),
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
    )
    ax.annotate(
        r"$t_{90}=0.086\,$s",
        xy=(0.086, 0.1),
        xytext=(0.105, 0.255),
        fontsize=10.0,
        color=BLUE,
        ha="left",
        arrowprops=dict(arrowstyle="-", color=BLUE, lw=1.0),
        bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=1.2),
    )
    ax.set_xlim(0, 0.3)
    ax.set_ylim(0, 1.05)
    ax.set_xlabel("time $t$ (s)", fontsize=10.5)
    ax.set_ylabel(r"$\|u(t)\|/\|u(0)\|$", fontsize=10.5)
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", frameon=False, fontsize=9.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    _save(fig, "fig_p2_reactor.png")


# ---------------------------------------------------------------- P8 choice 1
def fig_choice1_doe():
    _style(15)
    design = _load("design-benchmark.json")
    base = _load("baselines-benchmark.json")
    d = _vals_by(design["rows"], "method")
    b = _vals_by(base["rows"], "method", wanted={"random", "lhs"})

    labels = ["Random", "LHS only", "6+6\n(spectral + maximin)", "Pure spectral\ntop-12"]
    groups = [b["random"], b["lhs"], d["surrogate_prior"], d["surrogate_prior_top"]]
    colors = [LIGHTGRAY, LIGHTGRAY, ORANGE, BLUE]

    fig, ax = plt.subplots(figsize=(8.2, 3.35))
    rng = np.random.default_rng(7)
    xs = np.arange(len(groups))
    med = [float(np.median(g)) for g in groups]
    bars = ax.bar(xs, med, width=0.58, color=colors, alpha=0.85, zorder=2)
    for i, g in enumerate(groups):
        g = np.asarray(g, float)
        jitter = rng.uniform(-0.10, 0.10, size=len(g))
        ax.scatter(xs[i] + jitter, g, s=24, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=4)
        ax.text(
            xs[i],
            0.018,
            f"{med[i]:.3f}",
            ha="center",
            va="bottom",
            fontsize=14,
            color="white",
            fontweight="bold",
            zorder=6,
        )
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylabel("final $t_{90}$ (s, lower is better)")
    ax.set_ylim(0, 0.18)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.text(2, 0.145, "our first try", ha="center", fontsize=11, color=ORANGE)
    ax.text(3, 0.160, "data changed\nour final choice", ha="center", fontsize=11, color=BLUE)
    ax.set_title("Initial 12 true simulations (B=60, 5 seeds)", color=INK, pad=8)
    fig.tight_layout()
    _save(fig, "fig_choice1_doe.png")


# ---------------------------------------------------------------- P9 choice 2
def fig_choice2_surrogate():
    _style(15)
    cmp_ = _load("compare-parallel.json")["summary"]
    groups = [
        ("GP + spectral\nmean (ours)", cmp_["surrogate_prior"], BLUE),
        ("GP + constant\nmean", cmp_["surrogate_noprior"], LIGHTGRAY),
        ("RBF\ninterpolation", cmp_["surrogate_rbf"], LIGHTGRAY),
        ("Spectral ranking\nonly", cmp_["prior_only"], LIGHTGRAY),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    rng = np.random.default_rng(11)
    for i, (label, s, color) in enumerate(groups):
        vals = np.asarray(s["all"], float)
        med, lo, hi = float(np.median(vals)), float(vals.min()), float(vals.max())
        ax.errorbar(
            [i],
            [med],
            yerr=[[med - lo], [hi - med]],
            fmt="o",
            markersize=10,
            color=color,
            ecolor=color,
            elinewidth=1.8,
            capsize=5,
            zorder=4,
        )
        jx = i + rng.uniform(-0.09, 0.09, size=len(vals))
        ax.scatter(jx, vals, s=22, facecolor="white", edgecolor=INK, linewidth=0.7, zorder=5)
        ax.text(
            i + 0.13,
            med,
            f"{med:.3f}",
            ha="left",
            va="center",
            fontsize=12,
            color=color if color != LIGHTGRAY else SLATE,
            fontweight="bold",
        )
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[0] for g in groups], fontsize=12)
    ax.set_ylabel("final $t_{90}$ (s, lower is better)")
    ax.set_ylim(0.082, 0.106)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Surrogate models (a=20, B=60, 5 seeds)", color=INK, pad=8)
    ax.annotate(
        "tightest worst case",
        xy=(0, 0.090),
        xytext=(0.35, 0.102),
        fontsize=11,
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2),
    )
    fig.tight_layout()
    _save(fig, "fig_choice2_surrogate.png")


# ---------------------------------------------------------------- P10 choices 3-4
def fig_choice34():
    _style(15)
    design = _load("design-benchmark.json")
    local = _load("localopt-benchmark.json")
    polish = _load("polish-benchmark.json")
    acq_pi = _load("acq-pi.json")
    acq_exploit = _load("acq-exploit.json")
    ei = _vals_by(polish["rows"], "method", wanted={"surrogate_prior"})["surrogate_prior"]
    piv = _vals_by(acq_pi["rows"], "method")["surrogate_prior"]
    exploit = _vals_by(acq_exploit["rows"], "method")["surrogate_prior"]
    grid = _vals_by(local["rows"], "method")["surrogate_prior"]
    lbfgs = _vals_by(design["rows"], "method", wanted={"surrogate_prior"})["surrogate_prior"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.6, 3.4), gridspec_kw={"width_ratios": [1.12, 1]})
    rng = np.random.default_rng(3)
    # --- left: acquisition rule with the spectrum prior and polish
    acq_groups = [("EI", ei, LIGHTGRAY), ("PI\n(final)", piv, BLUE), ("exploit", exploit, GRAY)]
    for i, (label, vals, color) in enumerate(acq_groups):
        vals = np.asarray(vals, float)
        med, lo, hi = float(np.median(vals)), float(vals.min()), float(vals.max())
        ax1.errorbar([i], [med], yerr=[[med - lo], [hi - med]], fmt="o", markersize=10,
                     color=color, ecolor=color, elinewidth=1.8, capsize=4, zorder=4)
        ax1.scatter(i + rng.uniform(-0.09, 0.09, len(vals)), vals, s=16,
                    facecolor="white", edgecolor=INK, linewidth=0.6, zorder=5)
    ax1.axhline(0.085, ls=":", lw=1.1, color=SLATE)
    ax1.annotate("best worst-case", xy=(1, 0.085), xytext=(1.05, 0.0877),
                 fontsize=10.5, color=BLUE, ha="center")
    ax1.set_xticks(range(len(acq_groups)))
    ax1.set_xticklabels([g[0] for g in acq_groups], fontsize=11.5)
    ax1.set_xlim(-0.5, 2.5)
    ax1.set_ylim(0.0838, 0.0884)
    ax1.set_ylabel("final $t_{90}$ (s)")
    ax1.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax1.spines[s].set_visible(False)
    ax1.set_title("Choice 3: acquisition rule (+ polish)", color=INK, pad=8)

    # --- right: pool argmax vs L-BFGS-B
    for i, (vals, color, label) in enumerate([(grid, LIGHTGRAY, "pool argmax"), (lbfgs, BLUE, "L-BFGS-B")]):
        vals = np.asarray(vals, float)
        med, lo, hi = float(np.median(vals)), float(vals.min()), float(vals.max())
        ax2.errorbar([i], [med], yerr=[[med - lo], [hi - med]], fmt="o", markersize=11,
                     color=color, ecolor=color, elinewidth=2.0, capsize=5, zorder=4, label=label)
        ax2.scatter(i + rng.uniform(-0.08, 0.08, len(vals)), vals, s=20, facecolor="white",
                    edgecolor=INK, linewidth=0.7, zorder=5)
        ax2.text(i + 0.14, med, f"{med:.3f}", ha="left", va="center", fontsize=13,
                 color=color if color != LIGHTGRAY else SLATE, fontweight="bold")
    ax2.set_xticks([0, 1])
    ax2.set_xticklabels(["pool argmax", "L-BFGS-B"], fontsize=11.5)
    ax2.set_xlim(-0.45, 1.65)
    ax2.set_ylim(0.083, 0.101)
    ax2.set_ylabel("final $t_{90}$ (s)")
    ax2.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax2.spines[s].set_visible(False)
    ax2.set_title("Choice 4: inner optimizer (+7%)", color=INK, pad=8)
    ax2.annotate("", xy=(1.0, 0.089), xytext=(0, 0.096),
                 arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.2, ls="--"))
    fig.tight_layout()
    _save(fig, "fig_choice34.png")


# ---------------------------------------------------------------- P11 choice 5
def fig_choice5_cost():
    _style(14)
    mf = _load("mf-benchmark.json")["summary"]
    base = _load("baselines-benchmark.json")["summary"]["smf"]
    pts = [
        ("spectrum_only", "spectral only\n1.0 → 0.097", LIGHTGRAY, "o"),
        ("mf_f1", "all F1\n8.2 → 0.087", GRAY, "o"),
        ("mixed_f1_f2", "mixed F1+F2\n12.2 → 0.086", ORANGE, "o"),
        ("single_f2", "all F2\n61 → 0.089", BLUE, "o"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    for key, label, color, marker in pts:
        s = mf[key]
        ax.scatter([s["cost"]], [s["median"]], s=130, marker=marker, color=color,
                   edgecolor="white", linewidth=1.2, zorder=4)
        if key == "spectrum_only":
            ax.annotate(label, (s["cost"], s["median"]), xytext=(8, 6),
                        textcoords="offset points", fontsize=10.5, color=SLATE)
        elif key == "mf_f1":
            ax.annotate(label, (s["cost"], s["median"]), xytext=(-10, 10), ha="right",
                        textcoords="offset points", fontsize=10.5, color=color)
        elif key == "mixed_f1_f2":
            ax.annotate(label, (s["cost"], s["median"]), xytext=(10, 0), va="center",
                        textcoords="offset points", fontsize=11.5, color=color, fontweight="bold")
        else:
            ax.annotate(label, (s["cost"], s["median"]), xytext=(-10, 12),
                        textcoords="offset points", ha="right", fontsize=10.5, color=color)
    ax.scatter([60], [base["median"]], s=150, marker="D", color=RED,
               edgecolor="white", linewidth=1.2, zorder=4)
    ax.annotate("SMF baseline\n60 → 0.085", (60, base["median"]), xytext=(12, -3),
                textcoords="offset points", fontsize=10.5, color=RED)

    ax.set_xscale("log")
    ax.set_xlim(0.7, 130)
    ax.set_ylim(0.084, 0.100)
    ax.set_xlabel("equivalent full-fidelity cost (F2 evaluations, log scale)")
    ax.set_ylabel("final $t_{90}$ (s, lower is better)")
    ax.grid(alpha=0.25, which="both")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Budget–accuracy: 5-seed medians (a=20, B=60)", color=INK, pad=8)
    fig.tight_layout()
    _save(fig, "fig_choice5_cost.png")


# ---------------------------------------------------------------- P12 choice 6
def fig_choice6_polish():
    _style(15)
    design = _load("design-benchmark.json")["rows"]
    polish = _load("polish-benchmark.json")["rows"]
    base = _vals_by(design, "method")
    pol = _vals_by(polish, "method")
    configs = [("6+6 init", "surrogate_prior"), ("pure-spectral\ntop-12", "surrogate_prior_top")]

    fig, ax = plt.subplots(figsize=(8.2, 3.4))
    rng = np.random.default_rng(5)
    for i, (label, key) in enumerate(configs):
        bvals = np.asarray(base[key], float)
        pvals = np.asarray(pol[key], float)
        for dx, vals, color in [(-0.09, bvals, LIGHTGRAY), (0.09, pvals, BLUE)]:
            ax.scatter(i + dx + rng.uniform(-0.035, 0.035, len(vals)), vals,
                       s=22, color=color, alpha=0.6, zorder=3)
            med = float(np.median(vals))
            ax.scatter([i + dx], [med], s=150, marker="o", color=color,
                       edgecolor="white", linewidth=1.2, zorder=5)
        mb, mp = float(np.median(bvals)), float(np.median(pvals))
        ax.annotate("", xy=(i + 0.04, mp), xytext=(i - 0.04, mb),
                    arrowprops=dict(arrowstyle="->", color=BLUE, lw=1.8))
        ax.text(i, max(mb, mp) + 0.0010, f"{mb:.3f} → {mp:.3f}", ha="center", va="bottom",
                fontsize=12.5, color=INK, fontweight="bold")
    ax.axhline(0.085, ls="--", lw=1.2, color=RED)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["6+6 init", "pure-spectral top-12"], fontsize=12)
    ax.set_xlim(-0.5, 1.55)
    ax.set_ylim(0.0843, 0.0935)
    ax.set_ylabel("final $t_{90}$ (s, lower is better)")
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_title("Polish on the surrogate (a=20, B=60, 5 seeds)", color=INK, pad=8)
    ax.scatter([], [], s=110, color=LIGHTGRAY, label="without polish")
    ax.scatter([], [], s=110, color=BLUE, label="with polish")
    ax.plot([], [], ls="--", lw=1.2, color=RED, label="SMF baseline 0.085 (60 F2)")
    ax.legend(loc="upper right", frameon=False, fontsize=10.0)
    fig.tight_layout()
    _save(fig, "fig_choice6_polish.png")


# ---------------------------------------------------------------- P7 calibration
def fig_p7_calibration():
    _style(12)
    d = _load("landscape-calib-a20.json")
    rows = d["rows"]; st = d["stats"]
    true = np.array([r["true"] for r in rows], float)
    pred = np.array([r["pred"] for r in rows], float)
    ok = np.isfinite(true) & np.isfinite(pred) & (true > 0) & (pred > 0)
    beta = float(st["beta_median"])
    fig, ax = plt.subplots(figsize=(3.65, 3.25))
    ax.scatter(true[ok], pred[ok], s=20, color=BLUE, alpha=0.8,
               edgecolors="w", linewidths=0.5)
    lim = [min(true[ok].min(), pred[ok].min()) * 0.78,
           max(true[ok].max(), pred[ok].max()) * 1.18]
    ax.plot(lim, lim, "-", lw=1.1, color=SLATE, label="$y=x$")
    ax.plot(lim, [beta * v for v in lim], "--", lw=1.1, color=RED,
            label=f"$y={beta:.3f}x$")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ticks = [0.1, 0.2, 0.3, 0.5]
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(mticker.FixedLocator(ticks))
        axis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"{v:g}"))
        axis.set_minor_locator(mticker.NullLocator())
    ax.set_xlabel("true $t_{90}$ (s)")
    ax.set_ylabel("spectral prediction (s)")
    ax.set_title(f"$\\rho={st['spearman']:.3f}$, median $\\beta={beta:.3f}$", color=INK, pad=6)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    fig.tight_layout()
    _save(fig, "fig_p7_calibration.png")


# ---------------------------------------------------------------- P17 basins (bar version)
def fig_p17_basins():
    _style(12)
    stat = _load("terrain-a20.json")
    basins = sorted(stat["basins"], key=lambda b: b["t90"])
    frac = [b["frac"] * 100 for b in basins]
    other = 100 - sum(frac)
    labels = [f"{b['t90']:.3f}" for b in basins] + ["other"]
    vals = frac + [other]
    colors = []
    for j, b in enumerate(basins):
        if j == 0:
            colors.append(BLUE)          # global basin 0.055 s
        elif j == len(basins) - 1:
            colors.append(ORANGE)        # largest basin 0.203 s
        else:
            colors.append(LIGHTGRAY)
    colors.append("#cbd5e1")
    fig, ax = plt.subplots(figsize=(5.7, 2.75))
    xs = np.arange(len(vals))
    ax.bar(xs, vals, width=0.62, color=colors, alpha=0.95, zorder=2)
    for i, v in enumerate(vals):
        ax.text(i, v + 0.8, f"{v:.1f}%", ha="center", va="bottom", fontsize=11,
                color=INK, fontweight=("bold" if i in (0, len(vals) - 2) else "normal"))
    ax.text(0, max(vals) + 7.0, "global basin", ha="center", va="bottom", fontsize=10.5, color=BLUE)
    ax.text(len(vals) - 2, max(vals) + 7.0, "largest basin", ha="center", va="bottom",
            fontsize=10.5, color=ORANGE)
    ax.set_xticks(xs)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_xlabel("basin endpoint $t_{90}$ (s)")
    ax.set_ylabel("share of starts (%)")
    ax.set_ylim(0, 50)
    ax.set_title("Where 2000 random starts end: only 7.6% reach the global basin", color=INK, pad=6)
    ax.grid(axis="y", alpha=0.25)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig_p17_basins.png")


# ---------------------------------------------------------------- P18 phase tolerance
def fig_p18_tolerance():
    _style(12)
    d = _load("sensitivity.json")
    ph = d["phase"]
    phi = np.asarray(ph["phis"], float)
    t90 = np.asarray(ph["t90"], float)
    best = float(d["phi"])
    tmin = float(ph["t90_min"])
    deg = np.degrees((phi - best + np.pi) % (2 * np.pi) - np.pi)
    ok = np.isfinite(t90)
    order = np.argsort(deg)
    fig, ax = plt.subplots(figsize=(4.5, 3.2))
    ax.plot(deg[order][np.isfinite(t90[order])], t90[order][np.isfinite(t90[order])],
            "-o", ms=4, lw=1.5, color=BLUE)
    ymax = float(np.nanmax(t90[ok]))
    top0, top1 = ymax * 1.15, ymax * 1.65
    ax.scatter(deg[~ok], np.full(int((~ok).sum()), np.sqrt(top0 * top1)), marker="x",
               s=35, color=RED, label="no settling in 2 s", zorder=5)
    ax.axhspan(top0, top1, color=RED, alpha=0.06, lw=0)
    lo, hi = (float(v) for v in ph["window"])
    ax.axvspan(np.degrees(lo - best), np.degrees(hi - best), color=GREEN, alpha=0.17, lw=0)
    ax.axhline(tmin * 1.05, ls="--", lw=1.0, color=GREEN)
    ax.set_yscale("log")
    ax.set_xlim(-180, 180)
    ax.set_ylim(min(t90[ok].min() * 0.88, tmin * 0.88), top1 * 1.05)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("relative phase $\\Delta\\varphi$ (deg)")
    ax.set_ylabel("$t_{90}$ (s, log)")
    ax.set_title(f"24 phases (15° spacing); {ph['feasible_frac']*100:.0f}% feasible", color=INK, pad=6)
    ax.grid(alpha=0.25, which="both")
    ax.legend(loc="lower left", frameon=True, framealpha=0.85, edgecolor="none", fontsize=8.5)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    _save(fig, "fig_p18_tolerance.png")


def main(argv=None):
    fig_p2_reactor()
    fig_choice1_doe()
    fig_choice2_surrogate()
    fig_choice34()
    fig_choice5_cost()
    fig_choice6_polish()
    fig_p7_calibration()
    fig_p17_basins()
    fig_p18_tolerance()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
