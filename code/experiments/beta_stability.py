#!/usr/bin/env python3
"""β 稳定性扩充：在 50+ 个设计点上量 β = t90_true / (ln10/|μ|)。

用途：AMMO 里"粗模型 → 精模型"的比例因子 β 目前只有 24 个点（1.06±0.05），
这里扩到 60 点，并给出按 b（失配幅度）分层的分布——大失配区 β 会明显偏离 1。

用法：
    python beta_stability.py --n 60 --max-workers 8
"""
import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import os as _os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from core.paths import PROJECT_ROOT as ROOT
A = 20.0


def _job(x):
    from core.physics import make_problem
    prob = make_problem(a=A, lamhat0=A, N=100, M=2000)
    x = np.atleast_2d(x)
    t90 = float(prob.evaluator(x)[0])
    pr = float(prob.prior_fn(x)[0])
    c = float(np.exp(pr)) if np.isfinite(pr) else np.nan      # 谱预测的 t90
    beta = t90 / c if (np.isfinite(t90) and np.isfinite(c) and c > 0) else np.nan
    return dict(x=[float(v) for v in x[0]], t90=t90, c=c, beta=beta,
                lam_min=float(np.nan) if not np.isfinite(t90) else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--wait", type=int, default=600)
    ap.add_argument("--out", default=_os.path.join(ROOT, "data", "beta-stability.json"))
    args = ap.parse_args(argv)

    from experiments.run_parallel import n_workers_ok
    nw, ncpu, used, _, _ = n_workers_ok(args.max_workers)
    print(f"[probe] {ncpu} 核，占用 {used:.0f} → worker {nw}", flush=True)
    if nw < 1:
        print("[abort] 系统繁忙")
        return 1

    from core.config import ProblemConfig
    from opt.strategies import LHSDesign
    rng = np.random.default_rng(args.seed)
    cfg = ProblemConfig(a=A, lamhat0=A)
    X = LHSDesign().pool(type("C", (), {"n_pool": args.n, "seed": args.seed})(), cfg, rng)
    print(f"[run] {len(X)} 个设计点（LHS, λmin≥0 约束生效）", flush=True)

    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(nw) as ex:
        for i, r in enumerate(ex.map(_job, X, chunksize=1), 1):
            rows.append(r)
            if i % 10 == 0:
                print(f"  [{i}/{len(X)}] {time.perf_counter()-t0:.0f}s", flush=True)

    betas = np.array([r["beta"] for r in rows], float)
    infeas = int(np.sum(~np.isfinite([r["t90"] for r in rows])))
    ok = betas[np.isfinite(betas)]
    print("\n" + "=" * 56)
    print(f"有效点 {len(ok)}/{len(rows)}（其余 {infeas} 个 t90=inf 或谱不可用）")
    print(f"β 中位 {np.median(ok):.3f}  IQR [{np.percentile(ok,25):.3f}, {np.percentile(ok,75):.3f}]"
          f"  范围 [{ok.min():.3f}, {ok.max():.3f}]")
    # 按 b 分层（失配幅度）
    for lo, hi in [(0, 8), (8, 14), (14, 18), (18, 21)]:
        sel = [r for r in rows if lo <= r["x"][0] < hi and np.isfinite(r["beta"])]
        if sel:
            v = np.array([r["beta"] for r in sel])
            print(f"  b∈[{lo},{hi})：{len(v):3d} 点  β 中位 {np.median(v):.3f}  范围 "
                  f"[{v.min():.3f}, {v.max():.3f}]")
    print("=" * 56)

    with open(args.out, "w") as fh:
        json.dump(dict(n=len(rows), n_valid=len(ok), median=float(np.median(ok)),
                       iqr=[float(np.percentile(ok, 25)), float(np.percentile(ok, 75))],
                       min=float(ok.min()), max=float(ok.max()), rows=rows),
                  fh, ensure_ascii=False, indent=1)
    print(f"结果: {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
