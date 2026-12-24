#!/usr/bin/env python3
"""3D 参数-性能图：f(b,k,phi)=t90 的立方体散点云。

颜色 = t90（对数刻度，冷色快 / 暖色慢）。数据来自 `landscape.py` 的稠密谱网格。

用法
----
    # 静态图（a=20）
    python make_landscape_fig.py --tag a20

    # a 变化动画（先用 landscape.py --a-list 生成多档数据）
    python make_landscape_fig.py --anim --tags a5,a10,a15,a20,a25,a30,a35,a40,a45
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

# 中文字体（本机有 Noto Sans CJK JP，含简体字形）；负号用 ASCII 以免再缺字形
plt.rcParams.update({
    "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 12,
})

from core.paths import PROJECT_ROOT as ROOT
DATA = os.path.join(ROOT, "data")
FIGS = os.path.join(ROOT, "figures")

# 真值最优点：b 顶到物理上界 20、k≈0.9–0.95、φ≈2.5–2.85 是一块平坦带（真仿真 0.0850）。
# 注意与"谱最优点"（b=20, k=1.0, φ≈2.23）差约 0.5 rad —— 谱在局部相位上有系统偏差。
OPT = dict(b=20.0, k=0.95, phi=2.61, t90=0.0850)
OPT_SPECTRUM = dict(b=20.0, k=1.00, phi=2.23)   # 谱认为的最优点（真值 0.0895）


def load_calib(tag):
    """抽样真仿真的校准文件（可能不存在）。"""
    import json
    p = os.path.join(DATA, f"landscape-calib-{tag}.json")
    if not os.path.exists(p):
        return None
    return json.load(open(p))


def load(tag):
    d = np.load(os.path.join(DATA, f"landscape-{tag}.npz"))
    X, t90 = d["X"].astype(float), d["t90"].astype(float)
    a = float(d["meta"][0])
    fin = np.isfinite(t90)
    return X[fin], t90[fin], a


def scatter3d(ax, X, t90, a, norm=None, vmin=None, vmax=None, s=5, alpha=0.32,
              show_opt=True, max_points=14000, jitter=True, seed=0):
    """在给定 axes 上画点云（颜色 = t90, log 刻度）。

    网格点是规则排列的，3D 投影后会看出"条纹"；这里随机降采样 + 半格抖动，
    纯视觉打散（颜色仍对应原始格点值）。
    """
    rng = np.random.default_rng(seed)
    X, t90 = np.asarray(X, float), np.asarray(t90, float)
    if len(X) > max_points:
        idx = rng.choice(len(X), max_points, replace=False)
        X, t90 = X[idx], t90[idx]
    if jitter:
        step = np.array([0.5, 3.0 / 30.0, 2 * np.pi / 48.0])   # 对应默认网格步长
        X = X + (rng.random(X.shape) - 0.5) * 0.7 * step
    sc = ax.scatter(X[:, 0], X[:, 1], X[:, 2],
                    c=t90, s=s, alpha=alpha, cmap="coolwarm",
                    norm=norm, vmin=vmin, vmax=vmax, linewidths=0, depthshade=False)
    # 最优盆地（≤1.15× 最优）单独高亮：它只占可行点的 0.03%，不突出根本看不见
    if norm is not None and np.isfinite(t90).any():
        thr = 1.15 * float(np.nanmin(t90))
        sel = t90 <= thr
        if sel.any():
            ax.scatter(X[sel, 0], X[sel, 1], X[sel, 2], s=26, c="#15803d",
                       edgecolors="w", linewidths=0.5, depthshade=False,
                       label=f"optimal basin (≤1.15×, {100.0 * sel.mean():.2f}%)")
    if show_opt and abs(a - 20) < 1e-9:
        ax.scatter([OPT["b"]], [OPT["k"]], [OPT["phi"]], marker="*", s=430,
                   c="#0f172a", edgecolors="w", linewidths=1.0,
                   label=f"true optimum (t90={OPT['t90']:.3f} s)")
        ax.text(OPT["b"] - 1.6, OPT["k"] + 0.25, OPT["phi"] + 0.45,
                f"true optimum {OPT['t90']:.3f}s", fontsize=10, color="#0f172a")
        ax.scatter([OPT_SPECTRUM["b"]], [OPT_SPECTRUM["k"]], [OPT_SPECTRUM["phi"]],
                   marker="X", s=170, c="#b91c1c", edgecolors="w", linewidths=0.8,
                   label="spectrally optimal (true 0.0895 s)")
    ax.set_xlabel("$b$ (amplitude)", labelpad=6)
    ax.set_ylabel("$k$ (wavenumber)", labelpad=6)
    ax.set_zlabel("$\\varphi$ (phase)", labelpad=6)
    ax.set_xlim(0, max(20.0, a))
    ax.set_ylim(1, 4)
    ax.set_zlim(0, 2 * np.pi)
    ax.view_init(elev=22, azim=-58)
    ax.tick_params(labelsize=11, pad=1)
    return sc


def plot_calib(ax, calib, label_pt=True):
    """把抽样真仿真的点叠到图上（白色方块 + 黑边）。"""
    if not calib:
        return
    rows = calib["rows"]
    ok = [r for r in rows if np.isfinite(r["true"])]
    bad = [r for r in rows if not np.isfinite(r["true"])]
    if ok:
        ax.scatter([r["b"] for r in ok], [r["k"] for r in ok], [r["phi"] for r in ok],
                   marker="s", s=26, c="w", edgecolors="#111827", linewidths=0.7,
                   depthshade=False, label=f"true-sim samples ({len(ok)} feasible)")
    if bad:
        ax.scatter([r["b"] for r in bad], [r["k"] for r in bad], [r["phi"] for r in bad],
                   marker="x", s=24, c="#b91c1c", linewidths=1.0, depthshade=False,
                   label=f"true-sim: diverged ({len(bad)})")


def fig_one(tag, out):
    X, t90, a = load(tag)
    fig = plt.figure(figsize=(8.2, 7.0))
    ax = fig.add_subplot(111, projection="3d")
    norm = LogNorm(vmin=0.05, vmax=0.30)   # 96% 的点在 0.18–0.36，跨到 0.5 会把中间挤成白
    sc = scatter3d(ax, X, t90, a, norm=norm)
    calib = load_calib(tag)
    plot_calib(ax, calib)
    ax.set_title(f"Parameter–performance landscape  $t_{{90}}(b,k,\\varphi)$ (a={a:g}; color = spectral prediction, squares = true-simulation samples)", pad=14)
    ax.legend(loc="upper left", fontsize=10, frameon=False)
    cb = fig.colorbar(sc, ax=ax, shrink=0.62, pad=0.10)
    cb.set_label("$t_{90}$ (s, log): blue = fast, red = slow", fontsize=11)
    cb.ax.tick_params(labelsize=10)
    fig.tight_layout()
    p = os.path.join(FIGS, out)
    os.makedirs(FIGS, exist_ok=True)
    d = os.path.dirname(p)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"图: {p}")
    return p


def anim(tags, out_dir, prefix="landscape_anim"):
    """逐帧导 PNG（不依赖 FuncAnimation，便于 ffmpeg 合成）。"""
    os.makedirs(out_dir, exist_ok=True)
    norm = LogNorm(vmin=0.05, vmax=0.40)     # 全帧共用色标，颜色可比
    frames = []
    for i, tag in enumerate(tags):
        X, t90, a = load(tag)
        fig = plt.figure(figsize=(8.2, 7.0))
        ax = fig.add_subplot(111, projection="3d")
        if t90.size == 0:
            # 谱判全不可行（如 a=45）——但真仿真仍有解，必须用抽检说明，别写成"无可行"
            calib = load_calib(tag)
            n_all = len(calib["rows"]) if calib else 0
            ok = [r["true"] for r in calib["rows"] if np.isfinite(r["true"])] if calib else []
            ax.set_xlim(0, max(20.0, a)); ax.set_ylim(1, 4); ax.set_zlim(0, 2 * np.pi)
            ax.view_init(elev=22, azim=-58)
            ax.set_xlabel("b"); ax.set_ylabel("k"); ax.set_zlabel("φ")
            msg = "谱判：全部不可行（μ≥0）"
            if calib:
                msg += f"\n{len(ok)}/{n_all} true-sim samples feasible"
                if ok:
                    msg += f"，最好 {min(ok):.3f} s"
                msg += "\n=> spectral model misses the feasible set at large a (frozen-γ=0 assumption breaks down)"
            ax.text2D(0.5, 0.55, msg, transform=ax.transAxes,
                      ha="center", va="center", fontsize=13, color="#b91c1c", weight="bold")
            plot_calib(ax, calib)
            ax.set_title(f"a = {a:g}   ·   spectrally infeasible   |   {len(ok)}/{n_all} true-sim feasible",
                         pad=12, fontsize=13)
            p = os.path.join(out_dir, f"{prefix}_{i:03d}.png")
            fig.savefig(p, dpi=110); plt.close(fig)
            frames.append(p)
            print(f"  frame {i + 1}/{len(tags)}  a={a:g}  全不可行")
            continue
        calib = load_calib(tag)
        jb = int(np.argmin(t90))                      # 该档的谱最优点
        sc = scatter3d(ax, X, t90, a, norm=norm, s=3, alpha=0.28, show_opt=False)
        ax.scatter([X[jb, 0]], [X[jb, 1]], [X[jb, 2]], marker="*", s=380,
                   c="#0f172a", edgecolors="w", linewidths=1.0)
        ax.text(X[jb, 0] - 1.5, X[jb, 1] + 0.2, X[jb, 2] + 0.6,
                f"spectral best {t90[jb]:.3f}s", fontsize=10, color="#0f172a")
        plot_calib(ax, calib)
        ok = [r["true"] for r in calib["rows"] if np.isfinite(r["true"])] if calib else []
        extra = f"   |   true-sim {len(ok)}/{len(calib['rows'])}" if calib else ""
        ax.set_title(f"a = {a:g}   ·   谱判可行 {100.0 * np.isfinite(t90).mean():.0f}%{extra}",
                     pad=12, fontsize=13)
        cb = fig.colorbar(sc, ax=ax, shrink=0.62, pad=0.10)
        cb.set_label("t$_{90}$（s，log）：蓝=快", fontsize=10)
        cb.ax.tick_params(labelsize=9)
        fig.tight_layout()
        p = os.path.join(out_dir, f"{prefix}_{i:03d}.png")
        fig.savefig(p, dpi=110)             # 动画用 110 dpi 够
        plt.close(fig)
        frames.append(p)
        print(f"  frame {i + 1}/{len(tags)}  a={a:g}  best={t90[jb]:.4f}")
    return frames


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a20", help="单个 landscape 数据（静态图）")
    ap.add_argument("--out", default=os.path.join(ROOT, "figures", "viz", "fig_landscape-a20.png"))
    ap.add_argument("--anim", action="store_true", help="生成 a 动画的逐帧 PNG")
    ap.add_argument("--tags", default="a5,a10,a15,a20,a25,a30,a35,a40,a45")
    ap.add_argument("--out-dir", default="")
    args = ap.parse_args(argv)

    if args.anim:
        out_dir = args.out_dir or os.path.join(ROOT, "figures", "viz", "landscape_anim")
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        anim(tags, out_dir)
    else:
        fig_one(args.tag, args.out)


if __name__ == "__main__":
    main()
