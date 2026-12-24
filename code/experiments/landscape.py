#!/usr/bin/env python3
"""稠密谱网格：f(b,k,phi)=t90 的全局景观与局部极小诊断。

为什么需要它
------------
真仿真 1.6 s/次，3 参数空间里 60 次评估等于每维只有 ~4 个点，**根本看不清地形**。
但冻结谱（粗模型）只要 ~0.6 ms/点，可以在同一预算内把整个立方体扫一遍，
于是能直接回答评审批次里的那个问题：

    "f 可能不是凸的，采样点少的时候，会不会分辨不出局部最优点？"

做法：先用谱把地形算清（有几个坑、坑多深、最优盆地占多少体积），
再用少量真仿真在几个坑里各点一下，确认谱的排序没骗人。

顺带产出 3D 可视化（`make_landscape_fig.py`）所需的数据。

用法
----
    python landscape.py --a 20 --N 60 --nb 41 --nk 31 --nphi 48
    python landscape.py --a 20 --N 100 --nb 21 --nk 21 --nphi 24 --tag a20-n100
    python landscape.py --a-list 5,10,20,30,40 --N 60 --nb 25 --nk 21 --nphi 32   # 供 a 动画
"""
import argparse
import json
import os
import time

import numpy as np
from scipy.ndimage import minimum_filter

from core.config import Paths, ProblemConfig
from core.physics import make_problem
from core.paths import PROJECT_ROOT


def build_grid(a, nb, nk, nphi):
    """(b,k,phi) 网格。b 的上界按物理约束 b ≤ min(a, A−a)。"""
    cfg = ProblemConfig(a=a)
    bmax = float(cfg.ub[0])
    b = np.linspace(0.0, bmax, nb)
    k = np.linspace(cfg.lb[1], cfg.ub[1], nk)
    phi = np.linspace(0.0, 2 * np.pi, nphi, endpoint=False)
    B, K, P = np.meshgrid(b, k, phi, indexing="ij")
    X = np.column_stack([B.ravel(), K.ravel(), P.ravel()]).astype(np.float64)
    return X, b, k, phi


def local_minima(g, b, k, phi, t90_max=np.inf, b_floor=None):
    """3D 网格上的局部极小（φ 按周期处理，b/k 按边界最近值）。

    b=0 时 λ≡a，t90 与 (k,φ) 无关 —— 整张 b=0 平面是常数，会被检测成一大片
    假"局部极小"。用 b_floor 把这一层排掉（默认 bmax 的 1%）。
    返回 [(b,k,phi,t90), ...]，按 t90 升序。
    """
    nb, nk, nphi = g.shape
    # φ 周期：首尾相接
    gp = np.concatenate([g, g[:, :, :1]], axis=2)          # (nb,nk,nphi+1)
    # b/k 边界用最近值填充（不制造假极小）
    padded = np.pad(gp, ((1, 1), (1, 1), (0, 0)), mode="edge")
    mn = minimum_filter(padded, size=3, mode="nearest")
    core = mn[1:-1, 1:-1, :]                               # (nb,nk,nphi+1)
    with np.errstate(invalid="ignore"):
        mask = (g <= np.concatenate([core, core[:, :, :1]], axis=2)[:, :, :nphi] + 1e-12)
    mask &= np.isfinite(g)
    mask &= g <= t90_max
    if b_floor is None:
        b_floor = 0.01 * float(b[-1])
    if b_floor > 0:
        mask[b < b_floor, :, :] = False
    idx = np.argwhere(mask)
    out = [(float(b[i]), float(k[j]), float(phi[l]), float(g[i, j, l])) for i, j, l in idx]
    out.sort(key=lambda r: r[3])
    return out


def summarise(g, best):
    """地形统计：可行比例、最优盆地体积、深度分层。"""
    fin = np.isfinite(g)
    n_fin = int(fin.sum())
    if n_fin == 0:
        return dict(feasible=0)
    v = g[fin]
    return dict(
        feasible_frac=float(n_fin / g.size),
        n_feasible=n_fin,
        best_pred=float(v.min()),
        # "最优盆地"= 性能在最优 10% 以内的点占可行点的比例
        near_best_frac=float((v <= 1.10 * v.min()).mean()),
        # 性能分层：多少点比最优慢 1.5× / 2× / 3× 以上
        slower_than_1p5x=float((v > 1.5 * v.min()).mean()),
        slower_than_2x=float((v > 2.0 * v.min()).mean()),
        slower_than_3x=float((v > 3.0 * v.min()).mean()),
        p10=float(np.percentile(v, 10)), median=float(np.median(v)), p90=float(np.percentile(v, 90)),
    )


def run_one(a, N, nb, nk, nphi, paths, tag=None):
    tag = tag or f"a{a:g}"
    X, b, k, phi = build_grid(a, nb, nk, nphi)
    prob = make_problem(a=a, lamhat0=a, gamma=1.0, N=N, T=2.0, M=int(round(N * N / 5)))
    t0 = time.perf_counter()
    pr = prob.prior_fn(X)                     # log t90 预测；NaN = 谱不稳定（不可行）
    wall = time.perf_counter() - t0
    t90 = np.where(np.isfinite(pr), np.exp(pr), np.inf)
    g = t90.reshape(nb, nk, nphi)

    mins = local_minima(g, b, k, phi)
    stats = summarise(g, float(np.nanmin(g)) if np.isfinite(g).any() else np.inf)
    if "feasible_frac" not in stats:
        # 全不可行：λ 太大、控制器压不住（如 a=45 → λ≈45 ≫ π²，谱 μ≥0）
        print(f"[a={a:g}] N={N} grid={nb}x{nk}x{nphi}={g.size}  {wall:.1f}s — "
              f"**全部不可行**（谱 μ≥0，无镇定窗口）")
        mins = []
        stats = dict(feasible_frac=0.0, n_feasible=0, best_pred=float("inf"),
                     near_best_frac=0.0, slower_than_1p5x=0.0, slower_than_2x=0.0,
                     slower_than_3x=0.0, p10=float("inf"), median=float("inf"), p90=float("inf"))
    else:
        print(f"[a={a:g}] N={N} grid={nb}x{nk}x{nphi}={g.size}  {wall:.1f}s "
              f"({wall / g.size * 1e3:.2f} ms/point)")
        print(f"  可行 {stats['feasible_frac'] * 100:.1f}%  谱最优 {stats['best_pred']:.4f} s  "
              f"近最优(≤1.1×)占可行 {stats['near_best_frac'] * 100:.2f}%")
        print(f"  局部极小 {len(mins)} 个：")
        for r in mins[:8]:
            print(f"    b={r[0]:6.2f} k={r[1]:5.2f} phi={r[2]:5.2f}  t90pred={r[3]:.4f}")

    os.makedirs(paths.data, exist_ok=True)
    np.savez_compressed(
        os.path.join(paths.data, f"landscape-{tag}.npz"),
        X=X.astype(np.float32), t90=t90.astype(np.float32),
        b=b, k=k, phi=phi, shape=np.array([nb, nk, nphi]),
        meta=np.array([a, float(N)]),
    )
    with open(os.path.join(paths.data, f"landscape-{tag}.json"), "w") as fh:
        json.dump(dict(a=a, N=N, shape=[nb, nk, nphi], wall_s=wall,
                       stats=stats,
                       local_minima=[dict(b=r[0], k=r[1], phi=r[2], t90=r[3]) for r in mins]),
                  fh, ensure_ascii=False, indent=2)
    return dict(a=a, stats=stats, minima=mins)


def main(argv=None):
    ap = argparse.ArgumentParser(description="稠密谱网格：地形与局部极小诊断")
    ap.add_argument("--a", type=float, default=20.0)
    ap.add_argument("--a-list", default="", help="多个 a（逗号分隔，供动画用）")
    ap.add_argument("--N", type=int, default=60, help="谱用的空间网格（真仿真仍是 N=100）")
    ap.add_argument("--nb", type=int, default=41)
    ap.add_argument("--nk", type=int, default=31)
    ap.add_argument("--nphi", type=int, default=48)
    ap.add_argument("--tag", default="")
    args = ap.parse_args(argv)

    paths = Paths(root=str(PROJECT_ROOT))
    a_list = [float(s) for s in args.a_list.split(",")] if args.a_list else [args.a]
    rows = []
    for a in a_list:
        rows.append(run_one(a, args.N, args.nb, args.nk, args.nphi, paths,
                            tag=args.tag or (f"a{a:g}" if len(a_list) == 1 else f"a{a:g}")))
    if len(rows) > 1:
        with open(os.path.join(paths.data, "landscape-index.json"), "w") as fh:
            json.dump([dict(a=r["a"], best_pred=r["stats"]["best_pred"],
                            n_minima=len(r["minima"]),
                            near_best_frac=r["stats"]["near_best_frac"],
                            feasible_frac=r["stats"]["feasible_frac"]) for r in rows],
                      fh, ensure_ascii=False, indent=2)
        print(f"\n索引: {os.path.join(paths.data, 'landscape-index.json')}")


if __name__ == "__main__":
    main()
