#!/usr/bin/env python3
"""独立的 t90* 随外参变化曲线（从 sweep 存档读，不重跑）。

三组扫描各一个子图：a / N / γ。标注最优点与全局最好值。

用法：
    python make_t90_curve.py
    python make_t90_curve.py --out ../figures/sweep-t90-curves.png
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({
    "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 12,
})

from core.paths import PROJECT_ROOT as ROOT
SCANS = [("a-scan", "a", "a (mean reaction rate)"),
         ("N-scan", "N", "N (spatial grid)"),
         ("gamma-scan", "γ", "γ (adaptation gain)")]
COLORS = {"a-scan": "#2563eb", "N-scan": "#0f766e", "gamma-scan": "#b45309"}


def load(scan):
    p = os.path.join(ROOT, "data", "sweeps", scan, "index.json")
    rows = sorted(json.load(open(p))["rows"], key=lambda r: r["value"])
    return (np.array([r["value"] for r in rows]), np.array([r["best_f"] for r in rows]), rows)


def build(out=None):
    """画 t90* 随外参的三联图；返回输出路径。"""
    out = out or os.path.join(ROOT, "figures", "sweep-t90-curves.png")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    for ax, (scan, tag, xlabel) in zip(axes, SCANS):
        v, f, rows = load(scan)
        ax.plot(v, f, "-o", lw=1.8, ms=5, color=COLORS[scan])
        i = int(np.argmin(f))
        ax.scatter([v[i]], [f[i]], s=150, marker="*", c="#dc2626",
                   edgecolors="w", linewidths=1.0, zorder=5)
        ax.annotate(f"best {f[i]:.4f}\n{tag}={v[i]:g}", (v[i], f[i]),
                    textcoords="offset points", xytext=(8, 10), fontsize=9, color="#b91c1c")
        ax.axhline(f[i], ls=":", lw=1.0, color="#b91c1c", alpha=0.6)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("best $t_{90}^*$ (s)")
        if scan == "gamma-scan":
            ax.set_xscale("log")
            ax.set_xticks([0.1, 1, 10]); ax.set_xticklabels(["0.1", "1", "10"])
        ax.grid(alpha=0.3)
        ax.set_title(f"{scan} ({len(v)} settings, one full optimization each)", fontsize=11)

    fig.suptitle("Best $t_{90}^*$ vs. exogenous parameter (B=60, n_pool=1000, single seed)", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    d = os.path.dirname(out)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"图: {out}")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "viz", "sweep-t90-curves.png"))
    build(ap.parse_args(argv).out)


if __name__ == "__main__":
    main()
