#!/usr/bin/env python3
"""盆地真值验证：谱地形上的几个"盆地"在真仿真里是否真的存在。

背景：`terrain_analysis.py` 的吸引域统计跑在**谱预测地形**上（6 万点 × 1.6 s 的真值网格
= 27 小时，不可行）。这里抽每个盆地的代表点做真仿真，检查：
  ① 谱地形上的局部极小，真值是否也差（盆地真实存在）；
  ② 谱 vs 真值的排序是否保持（Spearman）；
  ③ 谱 top-12（我们初始设计的前提）真值是否真的好。

用法：
    python verify_terrain_truth.py --tag a20 --per-basin 5 --n-top 12
"""
import argparse
import json
import os

import numpy as np

from core.paths import PROJECT_ROOT as ROOT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a20")
    ap.add_argument("--per-basin", type=int, default=5, dest="per_basin")
    ap.add_argument("--n-top", type=int, default=12, dest="n_top")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    from core.physics import make_problem
    from scipy.stats import spearmanr

    d = np.load(os.path.join(ROOT, "data", f"landscape-{args.tag}.npz"))
    nb, nk, nphi = (int(v) for v in d["shape"])
    g = np.asarray(d["t90"], float).reshape(nb, nk, nphi)
    b_ax, k_ax, p_ax = d["b"], d["k"], d["phi"]
    a = float(d["meta"][0])

    terr_path = os.path.join(ROOT, "data", f"terrain-{args.tag}.json")
    terr = json.load(open(terr_path)) if os.path.exists(terr_path) else None
    basins = [bd["t90"] for bd in terr["basins"]] if terr else []

    rng = np.random.default_rng(args.seed)
    pts, tags = [], []

    # ① 各盆地代表点：找谱值最接近该 basin 值的格点，再在其 ±2 邻域抽 per_basin 个
    for bv in basins:
        idx = np.unravel_index(np.nanargmin(np.abs(g - bv)), g.shape)
        i0, j0, l0 = idx
        cand = []
        for _ in range(args.per_basin):
            i = int(np.clip(i0 + rng.integers(-2, 3), 0, nb - 1))
            j = int(np.clip(j0 + rng.integers(-2, 3), 0, nk - 1))
            l = int((l0 + rng.integers(-2, 3)) % nphi)
            cand.append((b_ax[i], k_ax[j], p_ax[l], g[i, j, l]))
        for c in cand:
            pts.append(c[:3]); tags.append(f"basin{bv:.3f}")

    # ② 谱 top-12（初始设计的前提）
    flat = g.ravel()
    order = np.argsort(np.where(np.isfinite(flat), flat, np.inf))[: args.n_top]
    for o in order:
        i, j, l = np.unravel_index(o, g.shape)
        pts.append((b_ax[i], k_ax[j], p_ax[l])); tags.append("spectrum_top12")

    X = np.array(pts, float)
    spec = np.array([g[np.argmin(np.abs(b_ax - x[0])),
                        np.argmin(np.abs(k_ax - x[1])),
                        np.argmin(np.abs(p_ax - x[2]))] for x in X])
    prob = make_problem(a=a, lamhat0=a, N=100, M=2000)
    truth = np.asarray(prob.evaluator(X), float)

    ok = np.isfinite(truth)
    print(f"[{args.tag}] 抽样 {len(X)} 点（{len(basins)} 个盆地 + 谱 top-{args.n_top}），"
          f"真值有效 {ok.sum()}")
    if ok.sum() > 2:
        rho = spearmanr(spec[ok], truth[ok]).correlation
        print(f"  谱 vs 真值：Spearman = {rho:.3f}，β 中位 = "
              f"{np.median(truth[ok] / np.maximum(spec[ok], 1e-9)):.3f}")

    print("\n  各盆地代表点的真值：")
    for bv in basins:
        sel = np.array([t == f"basin{bv:.3f}" for t in tags])
        tv = truth[sel]
        tv = tv[np.isfinite(tv)]
        if len(tv):
            print(f"    谱盆 {bv:.3f} → 真值中位 {np.median(tv):.3f}   "
                  f"范围 [{tv.min():.3f}, {tv.max():.3f}]  (n={len(tv)})")

    sel_top = np.array([t == "spectrum_top12" for t in tags])
    tv_top = truth[sel_top]
    tv_top = tv_top[np.isfinite(tv_top)]
    print(f"\n  谱 top-12 的真值：中位 {np.median(tv_top):.4f}  "
          f"范围 [{tv_top.min():.4f}, {tv_top.max():.4f}]  (n={len(tv_top)})")

    out = args.out or os.path.join(ROOT, "data", f"terrain-truth-{args.tag}.json")
    with open(out, "w") as fh:
        json.dump(dict(tag=args.tag,
                       spearman=float(spearmanr(spec[ok], truth[ok]).correlation) if ok.sum() > 2 else None,
                       basins=basins,
                       rows=[dict(tag=t, x=float(x[0]), y=float(x[1]), z=float(x[2]),
                                  spec=float(s), truth=float(v2))
                             for t, x, s, v2 in zip(tags, X, spec, truth)]),
                  fh, ensure_ascii=False, indent=1)
    print(f"结果: {out}")


if __name__ == "__main__":
    main()
