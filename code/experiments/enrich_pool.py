#!/usr/bin/env python3
"""给已有的 sweep 存档补上「候选池」字段（X_pool / pool_t90），供动画画成色块。

为什么能补而不重跑：候选池由 `LHSDesign.pool` 生成，只依赖 `seed` 与 `n_pool`
（`qmc.LatinHypercube(seed=cfg.seed)`），与优化轨迹无关；谱预测也是确定性的。

用法：
    python main.py enrich --scan a-scan
    python main.py enrich --scan N-scan --scan gamma-scan --scan method-compare
"""
import argparse
import glob
import os

import numpy as np

from core.config import OptConfig, ProblemConfig
from core.physics import make_problem

from core.paths import PROJECT_ROOT as ROOT


def enrich(path):
    with np.load(path) as d:
        data = {k: d[k] for k in d.files}
    if "X_pool" in data:
        return "skip"
    a, N, M, T, gamma, B, n_init, n_pool, seed = data["config"]
    # method-compare 的 npz 里 M/T/n_pool 存的是占位 0，这里回落到默认
    T = float(T) if T > 0 else 2.0
    M = int(M) if M > 0 else 2000
    n_pool = int(n_pool) if n_pool > 0 else 1000
    prob_cfg = ProblemConfig(a=float(a), lamhat0=float(a), N=int(N), T=T,
                             gamma=float(gamma) if gamma > 0 else 1.0, M=M)
    prob = make_problem(a=prob_cfg.a, lamhat0=prob_cfg.lamhat0, N=prob_cfg.N,
                        T=prob_cfg.T, gamma=prob_cfg.gamma, M=prob_cfg.M)
    # 与 LHSDesign.pool 完全同一套：LatinHypercube(seed=cfg.seed) → scale 到 [lb, ub]
    from scipy.stats import qmc
    s = qmc.LatinHypercube(d=3, scramble=True, seed=int(seed))
    X_pool = qmc.scale(s.random(n_pool), prob_cfg.lb, prob_cfg.ub)
    prior = prob.prior_fn(X_pool)                     # log t90 预测
    pool_t90 = np.where(np.isfinite(prior), np.exp(prior), np.inf)
    data["X_pool"] = X_pool
    data["pool_t90"] = pool_t90
    np.savez_compressed(path, **data)
    return f"{os.path.basename(path)}: pool {X_pool.shape[0]} 点，可行 {np.isfinite(pool_t90).sum()}"


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scan", action="append", required=True)
    args = ap.parse_args(argv)
    for sc in args.scan:
        files = sorted(glob.glob(os.path.join(ROOT, "data", "sweeps", sc, "*.npz")))
        print(f"[{sc}] {len(files)} 个 npz")
        for i, f in enumerate(files, 1):
            msg = enrich(f)
            print(f"  [{i}/{len(files)}] {msg}")


if __name__ == "__main__":
    main()
