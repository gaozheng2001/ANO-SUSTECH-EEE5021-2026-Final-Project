"""搜索过程回放（方案 A）：决策空间 + 相对改进 + 时间轴条带。

数据来自 `data/sweeps/<scan>/<tag>.npz`（X / F / best_so_far / X_pool / pool_t90），
**不重跑优化**。候选池由 `python main.py enrich --scan a-scan` 补。

    python main.py viz replay --tag a20              # 逐帧 PNG + mp4
    python main.py viz replay --tag a20 --gif        # 额外出 GIF
    python main.py viz replay --tag a20 --frames-only

三面板：
  左（全高）   (b, φ) 平面：hexbin 地形底纹（谱预测池）+ 12 个初始设计点（空心灰圈）
              + 已评估点（接受绿 / 持平金 / 拒绝浅灰 / 不收敛红叉）+ 本步橙环 + 历史最优金星
              + 物理上界 b ≤ min(a, 50-a) 的虚竖线
  右上         相对改进：best-so-far 相对“初始 12 点最好值”的百分比，x=12 分初始/BO
  右下         60 格时间轴条带：每格一次评估，颜色 = 状态，高度 = 本步 Δ，播放头随帧移动
"""
import argparse
import glob
import os
import shutil
import subprocess
import sys

import numpy as np

from core.paths import DATA_DIR
from viz.style import C, save, setup

OUT_DIR = os.path.join(str(DATA_DIR.parent), "figures", "viz")

STATUS_COLOR = {"init": "#94a3b8", "accept": C["green"], "tie": C["gold"],
                "reject": "#cbd5e1", "inf": C["red"]}


def load(scan, tag):
    p = os.path.join(DATA_DIR, "sweeps", scan, f"{tag}.npz")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    z = np.load(p, allow_pickle=True)
    return {k: z[k] for k in z.files}


def _status(F, bsf, n_init):
    out = []
    for i in range(len(F)):
        if not np.isfinite(F[i]):
            out.append("inf")
        elif i < n_init:
            out.append("init")
        else:
            prev = bsf[i - 1]
            d = F[i] - prev
            if d < -1e-12:
                out.append("accept")
            elif abs(d) <= 1e-12:
                out.append("tie")
            else:
                out.append("reject")
    return out


def _delta(i, F, bsf, n_init=0):
    """本步相对上一步最好值的变化（%）；不收敛返回 nan。"""
    if i == 0 or i < n_init or not np.isfinite(F[i]):
        return 0.0
    prev = bsf[i - 1]
    return float((F[i] - prev) / prev * 100.0) if prev > 0 else np.nan


def build_frames(z, out_dir, scan, tag, fps=10, hold_first=5, hold_last=12):
    import matplotlib.pyplot as plt
    setup(11)
    X, F, bsf = np.asarray(z["X"], float), np.asarray(z["F"], float), np.asarray(z["best_so_far"], float)
    cfg = z["config"]
    n_init = int(cfg[6]) if len(cfg) > 6 else 12
    a = float(z["value"])
    bmax = float(min(a, 50.0 - a))
    n = len(F)
    st = _status(F, bsf, n_init)
    bsf0 = float(bsf[n_init - 1]) if n_init <= n else float(bsf[0])
    delta = np.array([_delta(i, F, bsf, n_init) for i in range(n)], float)
    has_pool = ("X_pool" in z) and ("pool_t90" in z)

    # 帧序列：accept 重复 3 帧，首末 hold（信息自适应节奏）
    frame_ids = []
    for i in range(n):
        rep = 3 if st[i] == "accept" else 1
        if i == 0:
            rep = hold_first
        frame_ids += [i] * rep
    frame_ids += [n - 1] * hold_last

    fig = plt.figure(figsize=(14.2, 8.2))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 0.62],
                          wspace=0.22, hspace=0.30, left=0.07, right=0.985,
                          top=0.90, bottom=0.13)
    ax_main = fig.add_subplot(gs[:, 0])
    ax_conv = fig.add_subplot(gs[0, 1])
    ax_strip = fig.add_subplot(gs[1, 1])

    # ---- 左：地形底纹（hexbin，谱预测，仅明暗）
    if has_pool:
        Xp, Tp = np.asarray(z["X_pool"], float), np.asarray(z["pool_t90"], float)
        fin = np.isfinite(Tp)
        if fin.any():
            v5, v95 = np.percentile(Tp[fin], [5, 95])
            ax_main.hexbin(Xp[fin, 0], Xp[fin, 2], C=Tp[fin], gridsize=38, cmap="Greys",
                           mincnt=1, alpha=0.50, linewidths=0, vmin=v5, vmax=v95, zorder=0)
            ax_main.text(0.02, 0.015, "gray shading = spectral $t_{90}$ of the 1000-point pool (darker = slower)",
                         transform=ax_main.transAxes, fontsize=8.2, color=C["slate"])
    # 物理上界
    ax_main.axvline(bmax, ls="--", lw=1.2, color=C["red"], alpha=0.75, zorder=2)
    ax_main.text(bmax, 2 * np.pi * 0.985, f"  b ≤ min(a,50−a) = {bmax:g}",
                 color=C["red"], fontsize=8.8, ha="right", va="top", rotation=90)
    ax_main.set_xlim(0, bmax * 1.03)
    ax_main.set_ylim(-0.1, 2 * np.pi + 0.1)
    ax_main.set_xlabel("$b$ (amplitude)")
    ax_main.set_ylabel("$\\varphi$ (phase, rad)")
    ax_main.grid(alpha=0.25)

    # 初始设计：常驻空心灰圈
    ax_main.scatter(X[:n_init, 0], X[:n_init, 2], s=46, facecolors="none",
                    edgecolors="#64748b", lw=1.1, zorder=3, label="initial design (12 points)")
    sc_eval = ax_main.scatter([], [], s=34, zorder=4)
    sc_cur = ax_main.scatter([], [], s=170, facecolors="none", edgecolors=C["orange"],
                             lw=2.2, zorder=6)
    sc_best = ax_main.scatter([], [], s=210, marker="*", c=C["gold"], edgecolors="k",
                              lw=0.7, zorder=7)

    # ---- 右上：相对改进
    ax_conv.axhline(0, ls=":", lw=1.0, color=C["slate"])
    ax_conv.axvline(n_init, ls="--", lw=1.0, color=C["slate"], alpha=0.7)
    ax_conv.text(n_init + 0.4, 0.5, "initial design → BO", fontsize=8.2, color=C["slate"],
                 rotation=90, va="bottom")
    ln_rel, = ax_conv.plot([], [], "-", lw=2.0, color=C["green"], label="best-so-far")
    sc_rel = ax_conv.scatter([], [], s=24, zorder=4)
    ax_conv.set_xlim(-1, n + 1)
    ax_conv.set_ylim(-22, 4)
    ax_conv.set_xlabel("true simulations (evaluation index)")
    ax_conv.set_ylabel("improvement vs. initial best (%)")
    ax_conv.grid(alpha=0.3)
    ax_conv.legend(fontsize=8.4, frameon=False, loc="lower left")

    # ---- 右下：时间轴条带
    ax_strip.axvline(n_init, ls="--", lw=1.0, color=C["slate"], alpha=0.7)
    ax_strip.set_xlim(-1, n + 1)
    ax_strip.set_ylim(-38, 26)
    ax_strip.set_xlabel("evaluation index (one true simulation per cell)")
    ax_strip.set_ylabel("step improvement (−Δ, %; up = better)")
    ax_strip.grid(axis="y", alpha=0.3)
    ax_strip.axhline(0, lw=0.8, color=C["slate"], alpha=0.6)
    bars = None
    head = ax_strip.axvline(0, color=C["orange"], lw=1.6, zorder=5)

    supt = fig.suptitle("", fontsize=12.5)
    sub = fig.text(0.5, 0.935, "", ha="center", va="top", fontsize=10.2, color=C["slate"])

    # 图例（一次创建，放图外底部）
    from matplotlib.lines import Line2D
    handles = [
        Line2D([], [], marker="o", ls="", ms=7, mfc="none", mec="#64748b", mew=1.1,
               label="initial design"),
        Line2D([], [], marker="o", ls="", ms=7, color=C["green"], label="accepted (−Δ)"),
        Line2D([], [], marker="o", ls="", ms=7, color=C["gold"], label="tie (±0)"),
        Line2D([], [], marker="o", ls="", ms=7, color="#cbd5e1", label="rejected (+Δ)"),
        Line2D([], [], marker="x", ls="", ms=8, color=C["red"], label="not converged"),
        Line2D([], [], marker="o", ls="", ms=10, mfc="none", mec=C["orange"], mew=2.0,
               label="current step"),
        Line2D([], [], marker="*", ls="", ms=12, color=C["gold"], mec="k", label="historical best"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=7, frameon=False, fontsize=8.8,
               bbox_to_anchor=(0.5, 0.005))

    def draw(i):
        nonlocal bars
        # 左：已评估（跳过初始阶段，初始点已单独画）
        if i >= n_init:
            m = np.arange(n_init, i + 1)
            cols = [STATUS_COLOR[st[j]] for j in m]
            sc_eval.set_offsets(np.column_stack([X[m, 0], X[m, 2]]))
            sc_eval.set_facecolors(cols)
        else:
            sc_eval.set_offsets(np.empty((0, 2)))
        # 本步与最优
        sc_cur.set_offsets(X[[i]][:, [0, 2]])
        m = int(np.argmin(np.where(np.isfinite(F[:i + 1]), F[:i + 1], np.inf)))
        sc_best.set_offsets(X[[m]][:, [0, 2]])
        # 右上：相对改进
        xs = np.arange(i + 1)
        rel = (bsf[:i + 1] - bsf0) / bsf0 * 100
        ln_rel.set_data(xs, rel)
        fin = np.isfinite(F[:i + 1])
        sc_rel.set_offsets(np.column_stack([xs[fin], (F[:i + 1][fin] - bsf0) / bsf0 * 100]))
        sc_rel.set_facecolors([STATUS_COLOR[st[j]] for j in xs[fin]])
        # 右下：条带（每帧重画 60 根，开销很小）
        if bars is not None:
            bars.remove()
        h = np.where(np.isfinite(delta[:i + 1]), -delta[:i + 1], -35.0)
        cols = [STATUS_COLOR[st[j]] for j in range(i + 1)]
        bars = ax_strip.bar(np.arange(i + 1), h, color=cols, width=0.82, zorder=3)
        head.set_xdata([i, i])
        # 标题
        tag_i = {"init": f"initial design {i + 1}/{n_init}",
                 "accept": f"accepted  Δ={delta[i]:+.4f} s ({delta[i]:+.1f}%)",
                 "tie": "tie  Δ=0",
                 "reject": f"rejected  Δ={delta[i]:+.4f} s ({delta[i]:+.1f}%)",
                 "inf": "not converged (t90=∞)"}[st[i]]
        f_i = "∞" if not np.isfinite(F[i]) else f"{F[i]:.4f} s"
        supt.set_text(f"a={a:g}   evaluation {i + 1}/{n}   t90={f_i}   [{tag_i}]")
        sub.set_text(f"best-so-far = {bsf[i]:.4f} s"
                     f" ({(bsf[i] - bsf0) / bsf0 * 100:+.1f}% vs. initial best {bsf0:.4f})"
                     f"   best (b,k,φ) = ({X[m, 0]:.2f}, {X[m, 1]:.2f}, {X[m, 2]:.2f})")

    os.makedirs(out_dir, exist_ok=True)
    for f in glob.glob(os.path.join(out_dir, "f_*.png")):
        os.remove(f)
    last_id, paths = -1, []
    for k, i in enumerate(frame_ids):
        p = os.path.join(out_dir, f"f_{k:03d}.png")
        if i != last_id:
            draw(i)
            fig.savefig(p, dpi=150)
            last_id = i
        else:
            shutil.copyfile(paths[-1], p)          # hold 帧直接复制，省渲染
        paths.append(p)
        if k % 10 == 0 or k == len(frame_ids) - 1:
            print(f"  帧 {k + 1}/{len(frame_ids)}  (评估 {i + 1}/{n}, {st[i]})")
    plt.close(fig)
    return paths, frame_ids


def _ffmpeg(out_dir, name, fps, gif=False):
    mp4 = os.path.join(out_dir, f"{name}.mp4")
    subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i",
                    os.path.join(out_dir, "f_%03d.png"), "-c:v", "libx264",
                    "-pix_fmt", "yuv420p", "-crf", "20", "-movflags", "+faststart", mp4],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print(f"视频: {mp4}")
    if gif:
        gp = os.path.join(out_dir, f"{name}.gif")
        vf = ("scale=1000:-1:flags=lanczos,split[a][b];[a]palettegen[p];[b][p]paletteuse")
        subprocess.run(["ffmpeg", "-y", "-framerate", str(fps), "-i",
                        os.path.join(out_dir, "f_%03d.png"), "-vf", vf,
                        "-loop", "0", gp], check=True,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f"GIF: {gp}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="搜索过程回放（方案 A：决策空间 + 相对改进 + 时间轴）")
    ap.add_argument("--scan", default="a-scan")
    ap.add_argument("--tag", default="a20")
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--out", default="")
    ap.add_argument("--frames-only", action="store_true", dest="frames_only")
    ap.add_argument("--gif", action="store_true")
    args = ap.parse_args(argv)

    z = load(args.scan, args.tag)
    out_dir = args.out or os.path.join(OUT_DIR, f"replay_{args.tag}")
    paths, ids = build_frames(z, out_dir, args.scan, args.tag, fps=args.fps)
    print(f"帧目录: {out_dir}（{len(paths)} 帧 / {len(set(ids))} 个不同评估）")
    if not args.frames_only:
        try:
            _ffmpeg(out_dir, f"replay_{args.tag}", args.fps, gif=args.gif)
        except (FileNotFoundError, subprocess.CalledProcessError) as e:
            print(f"ffmpeg 不可用/失败（{e}）；手动执行：\n"
                  f"  ffmpeg -y -framerate {args.fps} -i {out_dir}/f_%03d.png "
                  f"-c:v libx264 -pix_fmt yuv420p -crf 20 {out_dir}/replay_{args.tag}.mp4")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
