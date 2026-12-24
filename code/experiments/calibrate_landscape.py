#!/usr/bin/env python3
"""在稠密谱网格上抽样做真仿真，量化"谱预测 vs 真值"的偏差（图的 ground-truth 校准）。

为什么需要它：`landscape.py` 用冻结谱（γ=0）算整个立方体，快（0.6 ms/点），
但谱在大失配/大 a 时会假阴/假阳——实测 a=45 时谱判"全部不可行"，
而真仿真（γ=1）仍有 0.16–0.25 的可行解。所以任何用谱做的图都必须**抽样真仿真校准**。

用法：
    python calibrate_landscape.py --tag a20 --n 40
    python calibrate_landscape.py --tag a45 --n 20      # 大 a 档（谱最不可靠）
"""
import argparse
import json
import os

import numpy as np

from core.config import Paths
from core.physics import make_problem

from core.paths import PROJECT_ROOT as ROOT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a20")
    ap.add_argument("--n", type=int, default=40, help="抽多少点做真仿真")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--M", type=int, default=2000)
    args = ap.parse_args(argv)

    paths = Paths(root=ROOT)
    d = np.load(os.path.join(paths.data, f"landscape-{args.tag}.npz"))
    X, pred = d["X"].astype(float), d["t90"].astype(float)
    a = float(d["meta"][0])
    fin = np.isfinite(pred)
    if fin.sum() == 0:                       # 谱判全不可行 → 仍然抽样验证（这正是最该验的情形）
        fin = np.ones(len(pred), bool)
    rng = np.random.default_rng(args.seed)
    idx = rng.choice(np.flatnonzero(fin), size=min(args.n, int(fin.sum())), replace=False)

    # λ̂0 必须等于 a（控制器只知均值）；漏了它，a≠20 时先验错、真值全发散（踩过）
    prob = make_problem(a=a, lamhat0=a, N=args.N, T=2.0, M=args.M)
    rows = []
    for j in idx:
        x = X[j]
        t90 = float(prob.evaluator(x[None, :])[0])
        rows.append(dict(b=float(x[0]), k=float(x[1]), phi=float(x[2]),
                         pred=float(pred[j]), true=t90))

    # 谱 vs 真值：只统计双方都有限的点（谱 NaN/Inf = 谱判不可行）
    both = [r for r in rows if np.isfinite(r["pred"]) and np.isfinite(r["true"])]
    pred_only = [r for r in rows if np.isfinite(r["pred"]) and not np.isfinite(r["true"])]
    true_only = [r for r in rows if not np.isfinite(r["pred"]) and np.isfinite(r["true"])]
    if both:
        beta = np.array([r["true"] / r["pred"] for r in both])
        stats = dict(n=len(rows), n_both=len(both), n_pred_only=len(pred_only),
                     n_true_only=len(true_only),
                     beta_median=float(np.median(beta)), beta_min=float(beta.min()),
                     beta_max=float(beta.max()),
                     spearman=float(_spearman([r["pred"] for r in both], [r["true"] for r in both])))
    else:
        stats = dict(n=len(rows), n_both=0, n_pred_only=len(pred_only),
                     n_true_only=len(true_only))
    print(f"[{args.tag}] 抽样 {len(rows)} 点：谱/真都有限 {stats['n_both']}，"
          f"谱有限但真值发散 {len(pred_only)}，谱判不可行但真值可行 {len(true_only)}")
    if both:
        print(f"  β = true/pred：median {stats['beta_median']:.2f}  "
              f"范围 [{stats['beta_min']:.2f}, {stats['beta_max']:.2f}]  "
              f"Spearman(排序一致性) {stats['spearman']:.3f}")

    out = os.path.join(paths.data, f"landscape-calib-{args.tag}.json")
    with open(out, "w") as fh:
        json.dump(dict(a=a, N=args.N, stats=stats, rows=rows), fh, ensure_ascii=False, indent=1)
    print(f"  → {out}")


def _spearman(x, y):
    from scipy.stats import spearmanr
    return spearmanr(x, y).correlation


if __name__ == "__main__":
    main()
