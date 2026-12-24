"""地形切片与吸引域（流域）图。

    python main.py viz slices     # 9 档 a 的 k–φ 切片矩阵（min over b）
    python main.py viz basins     # a=20 的 2000 起点流域 + 盆地产出占比
    python main.py viz terrain    # 两张一起出

数据：data/landscape-a*.npz（谱预测网格）、data/sweeps/a-scan/index.json（每档最优）、
data/terrain-a20-rows.npz（逐起点下降的起点/终点，由 main.py terrain 生成）。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from core.paths import DATA_DIR
from viz.style import C, save, setup

TAGS = [5, 10, 15, 20, 25, 30, 35, 40, 45]


def _load_json(*parts):
    with open(os.path.join(DATA_DIR, *parts), encoding="utf-8") as fh:
        return json.load(fh)


def _grid(tag):
    name = str(tag) if str(tag).startswith("a") else f"a{tag}"
    d = np.load(os.path.join(DATA_DIR, f"landscape-{name}.npz"))
    nb, nk, nphi = (int(v) for v in d["shape"])
    g = np.asarray(d["t90"], float).reshape(nb, nk, nphi)
    return g, np.asarray(d["b"], float), np.asarray(d["k"], float), np.asarray(d["phi"], float)


# ------------------------------------------------------------ 1. k–φ 切片矩阵
def plot_slices(out=None):
    """9 档 a：k–φ 切片（每个 (k,φ) 取 min over b 的谱预测 t90）。"""
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    setup(11)
    best = {int(r["value"]): r for r in _load_json("sweeps", "a-scan", "index.json")["rows"]}
    grids = [(_g := _grid(tag)) for tag in TAGS]
    vmin = min(float(np.nanmin(g[0][np.isfinite(g[0])])) for g in grids)
    vmax = 0.25
    norm = LogNorm(vmin=max(vmin, 1e-3), vmax=vmax)

    fig, axes = plt.subplots(3, 3, figsize=(13.4, 10.4), sharex=True, sharey=True)
    im = None
    for ax, tag, (g, b, k, phi) in zip(axes.ravel(), TAGS, grids):
        T = np.nanmin(np.where(np.isfinite(g), g, np.inf), axis=0)      # (nk, nphi)
        T = np.where(np.isfinite(T), T, np.nan)
        K, P = np.meshgrid(k, np.append(phi, 2 * np.pi), indexing="ij")
        im = ax.pcolormesh(P, K, np.hstack([T, T[:, :1]]), shading="auto",
                           cmap="viridis_r", norm=norm)
        r = best.get(tag)
        if r:
            kk, pp = r["best_x"][1], r["best_x"][2]
            ax.scatter([pp], [kk], s=120, marker="*", c=C["gold"], edgecolors="k",
                       lw=0.6, zorder=5)
            ax.set_title(f"a={tag}   $t^*_{{90}}$={r['best_f']:.4f}", fontsize=10)
        ax.set_xticks([0, np.pi, 2 * np.pi])
        ax.set_xticklabels(["0", "π", "2π"])
        ax.tick_params(labelsize=8.5)
    for ax in axes[-1]:
        ax.set_xlabel("$\\varphi$ (phase)", fontsize=9.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("$k$ (wavenumber)", fontsize=9.5)
    cb = fig.colorbar(im, ax=axes, shrink=0.82, pad=0.02)
    cb.set_label("$t_{90}$ (s, spectral prediction; log)")
    from matplotlib.ticker import FuncFormatter
    cb.set_ticks([0.06, 0.1, 0.2])
    cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    cb.ax.minorticks_off()
    fig.suptitle("$k$–$\\varphi$ slices: each cell = min over $b$ of spectral $t_{90}$; "
                 "star = optimal $(k^*,\\varphi^*)$ for that $a$", fontsize=12)
    return save(fig, out or "fig_slices_kphi.png")


# ------------------------------------------------------------ 2. 流域（吸引域）图
def plot_basins(out=None):
    """a=20 的 2000 个随机起点沿最速下降流入哪个盆地。"""
    import matplotlib.pyplot as plt
    setup(11)
    rows = np.load(os.path.join(DATA_DIR, "terrain-a20-rows.npz"))
    st, en, ev = rows["start"], rows["end"], rows["end_val"]
    _, b, k, phi = _grid("a20")
    # 索引 → 物理坐标（st/en 是网格下标，不是 b/k 值）
    sb, sk = b[st[:, 0]], k[st[:, 1]]
    eb, ek = b[en[:, 0]], k[en[:, 1]]
    stat = _load_json("terrain-a20.json")
    basins = stat["basins"]

    # 与 terrain_analysis 一致：按 round(end_val,3) 归到前 5 个盆地
    colors = ["#94a3b8", C["blue"], C["teal"], C["orange"], C["purple"]]
    labels = [f"t90={bs['t90']:.3f} ({bs['frac']*100:.1f}%)" for bs in basins]
    key = np.round(ev, 3)
    basin_of = np.full(len(ev), -1)
    for i, bs in enumerate(basins):
        basin_of[key == round(bs["t90"], 3)] = i

    fig = plt.figure(figsize=(13.0, 5.4))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1.0], wspace=0.26)
    ax = fig.add_subplot(gs[0, 0])
    # 起点（半透明小点，按流入的盆地着色）与终点（大点）
    for i in range(len(basins)):
        m = basin_of == i
        if not m.any():
            continue
        ax.scatter(sb[m], sk[m], s=5, color=colors[i], alpha=0.30, lw=0)
        ax.scatter(eb[m], ek[m], s=16, color=colors[i], alpha=0.85, lw=0,
                   label=f"→ {labels[i]}")
    m = basin_of < 0
    if m.any():
        ax.scatter(sb[m], sk[m], s=5, color=C["slate"], alpha=0.25, lw=0)
        ax.scatter(eb[m], ek[m], s=14, color=C["slate"], alpha=0.7, lw=0,
                   label="other basins")
    # 抽样 120 条起点→终点箭头
    rng = np.random.default_rng(0)
    sel = rng.choice(len(st), size=min(120, len(st)), replace=False)
    for j in sel:
        i = basin_of[j]
        ax.annotate("", xy=(eb[j], ek[j]), xytext=(sb[j], sk[j]),
                    arrowprops=dict(arrowstyle="-", lw=0.5, alpha=0.25,
                                    color=colors[i] if i >= 0 else C["slate"]))
    ax.set_xlabel("$b$ (amplitude)"); ax.set_ylabel("$k$ (wavenumber)")
    ax.set_title("a=20: 2000 random starts → local minima (b–k projection)", fontsize=10.5)
    ax.legend(fontsize=7.6, frameon=False, loc="upper left", markerscale=1.4)

    # 右：盆地占比条形图
    ax2 = fig.add_subplot(gs[0, 1])
    ts = [bs["t90"] for bs in basins]
    fr = [bs["frac"] * 100 for bs in basins]
    bars = ax2.barh(range(len(ts)), fr, color=colors[:len(ts)], alpha=0.85, height=0.62)
    ax2.set_yticks(range(len(ts)))
    ax2.set_yticklabels([f"{t:.3f}" for t in ts], fontsize=9)
    ax2.invert_yaxis()
    ax2.set_xlabel("fraction of starts (%)")
    ax2.set_ylabel("end-point $t_{90}$ (s)")
    ax2.set_title(f"Basin occupancy: near-optimal {stat['near_optimal_frac']*100:.1f}%", fontsize=10.5)
    for i, (bar, f) in enumerate(zip(bars, fr)):
        ax2.text(f + 0.6, bar.get_y() + bar.get_height() / 2, f"{f:.1f}%", va="center",
                 fontsize=8.5)
    ax2.set_xlim(0, max(fr) * 1.18)
    ax2.grid(axis="x", alpha=0.3)
    # 页面标题 + 图注已经讲了同一件事；去掉 suptitle，图更紧凑（PPT 里不重复标题）
    # fig.suptitle("Basins of attraction: ...", fontsize=11)
    return save(fig, out or "fig_terrain_basins.png")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("用法: python main.py viz <slices|basins|terrain> [--out 文件名]")
        return 0
    cmd, rest = argv[0], argv[1:]
    ap = argparse.ArgumentParser(description=f"viz {cmd}")
    ap.add_argument("--out", default="")
    args = ap.parse_args(rest)
    if cmd == "slices":
        plot_slices(args.out or None)
    elif cmd == "basins":
        plot_basins(args.out or None)
    elif cmd == "terrain":
        plot_slices(None); plot_basins(None)
    else:
        print(f"未知子命令：{cmd}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
