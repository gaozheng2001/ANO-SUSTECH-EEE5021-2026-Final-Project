#!/usr/bin/env python3
"""地形分析：从随机起点沿最速下降（在谱预测网格上）走，统计落入哪个局部极小。

回答"f 是不是'单盆地 + 斜坡小起伏'"：如果绝大多数起点都流向全局最优盆地，
那 EI 的探索项确实是"浪费"；如果盆地分散，探索就是必要的。

用法：
    python terrain_analysis.py --tag a20 --n-starts 2000
"""
import argparse
import json
import os

import numpy as np

from core.paths import PROJECT_ROOT as ROOT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a20")
    ap.add_argument("--n-starts", type=int, default=2000, dest="n_starts")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    d = np.load(os.path.join(ROOT, "data", f"landscape-{args.tag}.npz"))
    nb, nk, nphi = (int(v) for v in d["shape"])
    g = np.asarray(d["t90"], float).reshape(nb, nk, nphi)
    g = np.where(np.isfinite(g), g, np.inf)

    rng = np.random.default_rng(args.seed)
    idx = np.column_stack([
        rng.integers(0, nb, args.n_starts),
        rng.integers(0, nk, args.n_starts),
        rng.integers(0, nphi, args.n_starts),
    ])
    # 26 邻域（φ 周期）
    offs = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1)
            if not (a == 0 and b == 0 and c == 0)]
    cur = idx.copy()
    for _ in range(400):
        i, j, l = cur[:, 0], cur[:, 1], cur[:, 2]
        best_val = g[i, j, l].copy()
        best_pos = cur.copy()
        for da, db, dc in offs:
            ii = np.clip(i + da, 0, nb - 1)
            jj = np.clip(j + db, 0, nk - 1)
            ll = (l + dc) % nphi
            v = g[ii, jj, ll]
            m = v < best_val - 1e-12
            best_val[m] = v[m]
            best_pos[m] = np.column_stack([ii[m], jj[m], ll[m]])
        moved = np.any(best_pos != cur, axis=1)
        cur = best_pos
        if not moved.any():
            break

    # 终点按 t90 分组
    end_val = g[cur[:, 0], cur[:, 1], cur[:, 2]]
    gmin = float(np.nanmin(g))
    near = end_val <= 1.05 * gmin
    sort_val = np.sort(end_val)
    print(f"[{args.tag}] {args.n_starts} 个随机起点，最速下降到局部极小：")
    print(f"  落到最优盆地（≤1.05×最优）：{near.mean()*100:.1f}%")
    print(f"  终点 t90 分位：p10={np.percentile(end_val,10):.4f} "
          f"p50={np.percentile(end_val,50):.4f} p90={np.percentile(end_val,90):.4f}")
    # 前 5 个吸引域（按终点值聚类：简单四舍五入）
    keys = np.round(end_val, 3)
    uniq, cnt = np.unique(keys, return_counts=True)
    order = np.argsort(-cnt)[:5]
    print("  最大的 5 个吸引域（终点 t90 → 占比）：")
    for k in order:
        print(f"    {uniq[k]:.3f} → {cnt[k]/len(end_val)*100:.1f}%")

    # 保存逐起点的起点/终点（供“流域图”复用，不必重跑下降）
    rows_path = os.path.join(ROOT, "data", f"terrain-{args.tag}-rows.npz")
    np.savez_compressed(rows_path, start=idx, end=cur, end_val=end_val)

    out = args.out or os.path.join(ROOT, "data", f"terrain-{args.tag}.json")
    with open(out, "w") as fh:
        json.dump(dict(tag=args.tag, n_starts=args.n_starts,
                       near_optimal_frac=float(near.mean()),
                       p10=float(np.percentile(end_val, 10)),
                       p50=float(np.percentile(end_val, 50)),
                       p90=float(np.percentile(end_val, 90)),
                       basins=[dict(t90=float(uniq[k]), frac=float(cnt[k]/len(end_val)))
                               for k in order]), fh, ensure_ascii=False, indent=1)
    print(f"结果: {out}\n逐起点: {rows_path}")


if __name__ == "__main__":
    main()
