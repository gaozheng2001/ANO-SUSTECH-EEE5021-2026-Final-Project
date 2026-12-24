#!/usr/bin/env python3
"""把 `sweep.py` 的存档画成动画：每一帧 = 一个外参档的**完整优化结果**。

画面（按用户设计）：
- 左：3D 参数空间 (b,k,φ)
    · 圆形 = 该档的初始采样点（前 n_init 个真仿真）
    · 方形 = 优化后按 t90 排序的前 k 个点（k 默认 10）
    · 颜色 = t90（蓝=快、红=慢）
- 右：该档最优的 λ(x) 二维波形（101 点）+ 峰值位置标注
- 底部：best t90 随外参变化的累积曲线（每帧加一个点）

用法：
    python make_sweep_anim.py --scan a-scan                    # 出 frames/
    python make_sweep_anim.py --scan a-scan --xlabel a
然后 ffmpeg：
    ffmpeg -y -framerate 3 -i figures/sweep_anim/f_%03d.png \
        -vf "scale=trunc(iw/2)*2:trunc(ih/2)*2" -c:v libx264 -pix_fmt yuv420p -crf 20 out.mp4
"""
import argparse
import glob
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

plt.rcParams.update({
    "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
    "axes.unicode_minus": False,
    "font.size": 12,
})

from core.paths import PROJECT_ROOT as ROOT


def load_scan(scan):
    d = os.path.join(ROOT, "data", "sweeps", scan)
    idx = json.load(open(os.path.join(d, "index.json")))
    rows = sorted(idx["rows"], key=lambda r: r["value"])
    return d, rows


def draw_frame(row, rows_all, out_png, k_top=10):
    d = np.load(row["path"])
    a_val = float(d["config"][0])      # 物理 a（N/γ 扫描时 a 固定 20，不能拿 value 当 a）
    value = float(d["value"])          # 本次扫描的外参取值
    X_init, F_init = d["X_init"], d["F_init"]
    topk_X, topk_F = d["topk_X"][:k_top], d["topk_F"][:k_top]
    lam_x, lam_best = d["lam_x"], d["lam_best"]

    fig = plt.figure(figsize=(12.6, 6.4))
    # 手动布局：3D 轴需要更多空间，tight_layout 处理不好 3D+2D 混排
    ax = fig.add_axes([0.00, 0.06, 0.46, 0.82], projection="3d")
    cax = fig.add_axes([0.475, 0.24, 0.010, 0.48])
    vnorm = LogNorm(vmin=0.05, vmax=0.4)
    sc = None
    if "X_pool" in d.files:
        # 候选池（n_pool=1000）：小点、无边框，按谱预测上色 —— 形成"色块"
        Xp, tp = d["X_pool"], d["pool_t90"]
        okp = np.isfinite(tp)
        sc = ax.scatter(Xp[okp, 0], Xp[okp, 1], Xp[okp, 2], c=tp[okp],
                        cmap="coolwarm", norm=vnorm, marker="o", s=5,
                        alpha=0.45, linewidths=0, depthshade=False,
                        label=f"pool {int(okp.sum())} (spectral)")
    ax.scatter(X_init[:, 0], X_init[:, 1], X_init[:, 2], c=F_init,
               cmap="coolwarm", norm=vnorm, marker="o", s=48, alpha=0.95,
               linewidths=0, depthshade=False, label="初始采样（真仿真）")
    ax.scatter(topk_X[:, 0], topk_X[:, 1], topk_X[:, 2], marker="s", s=80,
               c=topk_F, cmap="coolwarm", norm=vnorm,
               edgecolors="#111827", linewidths=1.2, depthshade=False,
               label=f"top {len(topk_F)} after optimization (squares)")
    b, k, phi = (float(v) for v in d["best_x"])
    ax.scatter([b], [k], [phi], marker="*", s=420, c="#0f172a",
               edgecolors="w", linewidths=1.0, depthshade=False, label="best")
    ax.set_xlabel("$b$ (amplitude)", labelpad=6)
    ax.set_ylabel("$k$ (wavenumber)", labelpad=6)
    ax.set_zlabel("$\\varphi$ (phase)", labelpad=6)
    ax.set_xlim(0, max(20.0, min(50.0, a_val) * 0.55) if row["axis"] == "a" else 20.0)
    ax.set_ylim(1, 4); ax.set_zlim(0, 2 * np.pi)
    ax.view_init(elev=22, azim=-58)
    ax.tick_params(labelsize=10, pad=1)
    ax.legend(loc="upper left", fontsize=9, frameon=False)
    cb = fig.colorbar(sc, cax=cax) if sc is not None else None
    if cb is not None:
        cb.set_label("t$_{90}$（s）：蓝=快，红=慢", fontsize=10)
        cb.ax.tick_params(labelsize=9)
    lab = "a" if row["axis"] == "a" else ("N" if row["axis"] == "N" else "γ")
    ax.set_title(f"{lab} = {value:g}   best t$_{{90}}$ = {float(d['best_f']):.4f} s", pad=12)

    ax2 = fig.add_axes([0.60, 0.12, 0.37, 0.74])
    ax2.plot(lam_x, lam_best, lw=2.4, color="#0f766e")
    ax2.fill_between(lam_x, 0, lam_best, color="#0f766e", alpha=0.12)
    i_pk = int(np.argmax(lam_best))
    ax2.axvline(lam_x[i_pk], ls="--", lw=1.0, color="#b91c1c")
    ax2.annotate(f"峰 x≈{lam_x[i_pk]:.2f}", (lam_x[i_pk], lam_best[i_pk]),
                 textcoords="offset points", xytext=(6, -14), fontsize=9, color="#b91c1c")
    ax2.axhline(a_val, ls=":", lw=1.1, color="#475569")
    ax2.text(0.01, a_val, f" mean a={a_val:g}", va="bottom", fontsize=9, color="#475569")
    ax2.set_xlabel("x（轴向）"); ax2.set_ylabel("λ(x)")
    ax2.set_xlim(0, 1); ax2.set_ylim(0, 50.0)      # 固定 0–50，跨帧可比
    ax2.grid(alpha=0.3)
    ax2.set_title("optimal $\\lambda(x)$ profile", fontsize=11)

    fig.suptitle(f"Exogenous scan: {row['axis']} (one full optimization per frame, "
                 f"B={int(d['config'][5])}, n_pool={int(d['config'][7])}, a={a_val:g})",
                 fontsize=12, y=0.985)
    fig.savefig(out_png, dpi=100)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", required=True)
    ap.add_argument("--out", default="")
    ap.add_argument("--k-top", type=int, default=10, dest="k_top")
    ap.add_argument("--only", type=int, default=-1, help="只渲染第 i 帧（调试用）")
    args = ap.parse_args(argv)

    data_dir, rows = load_scan(args.scan)
    out_dir = args.out or os.path.join(ROOT, "figures", "viz", f"sweep_anim_{args.scan}")
    os.makedirs(out_dir, exist_ok=True)
    for i, row in enumerate(rows):
        if args.only >= 0 and i != args.only:
            continue
        p = os.path.join(out_dir, f"f_{i:03d}.png")
        draw_frame(row, rows, p, k_top=args.k_top)
        print(f"  [{i+1}/{len(rows)}] {row['tag']:8s} best={row['best_f']:.4f}")
    print(f"帧目录: {out_dir}")


if __name__ == "__main__":
    main()
