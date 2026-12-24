#!/usr/bin/env python3
"""多保真预算效率：同精度下，不同保真策略各需多少"F2 等效"真仿真。

变体：
    single_f2     全用 F2（N=100, M=2000）跑完整优化（B=60）           —— 基线
    mf_f1         全用 F1（N=50,  M=500） 跑完整优化，最后 F2 复核最优
    lhs_f1        同预算随机/LHS + F1，最后 F2 复核（无代理基线）
    spectrum_only 直接取候选池里谱最优的点，F2 复核（0 次真仿真）

指标：
    t90_f2     最终用 F2 复核的 t90（同精度判据：≤ 0.09）
    f2_equiv   本次实验消耗的"F2 等效次数"（F1 按实测成本比折算）
    wall       墙钟耗时

用法：
    python mf_benchmark.py --seeds 0,1,2,3,4 --max-workers 16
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
VARIANTS = ["single_f2", "mf_f1", "mixed_f1_f2", "lhs_f1", "spectrum_only"]


def _job(spec):
    variant, seed, cfg = spec
    from core.config import OptConfig, ProblemConfig
    from opt.runner import run_one
    from core.physics import make_problem
    from opt.strategies import LHSDesign

    t0 = time.perf_counter()
    if variant == "mixed_f1_f2":
        # 混合保真：F1 跑完整优化 → 取 F1 下最好的 k 个点 → F2 复核 → 取最好
        opt_cfg = OptConfig(B=cfg["B"], n_pool=cfg["n_pool"], seed=seed, verbose=False,
                            acq="ei", polish=False)   # 与归档 mf-benchmark.json 一致
        res, _ = run_one("surrogate_prior", ProblemConfig(a=A, lamhat0=A, N=50, M=500), opt_cfg,
                         logger=lambda *a, **k: None)
        F1 = np.asarray(res.F, float)
        order = np.argsort(np.where(np.isfinite(F1), F1, np.inf))[: cfg["k_f2"]]
        cand = np.asarray(res.X, float)[order]
        prob_f2 = make_problem(a=A, lamhat0=A, N=100, M=2000)
        t90s = np.asarray(prob_f2.evaluator(cand), float)
        j = int(np.nanargmin(np.where(np.isfinite(t90s), t90s, np.inf)))
        x_best = cand[j]
        wall = time.perf_counter() - t0
        return dict(variant=variant, seed=seed, t90_f2=float(t90s[j]),
                    x=[float(v) for v in x_best],
                    n_f1=cfg["B"], n_f2=cfg["k_f2"],
                    f2_equiv=cfg["B"] * cfg["ratio_f1"] + cfg["k_f2"],
                    wall=wall)
    if variant == "spectrum_only":
        prob_cfg = ProblemConfig(a=A, lamhat0=A)
        prob = make_problem(a=A, lamhat0=A, N=prob_cfg.N, M=prob_cfg.M)
        rng = np.random.default_rng(seed)
        X_pool = LHSDesign().pool(OptConfig(n_pool=cfg["n_pool"], seed=seed), prob_cfg, rng)
        prior = prob.prior_fn(X_pool)
        j = int(np.nanargmin(np.where(np.isfinite(prior), prior, np.inf)))
        x_best = X_pool[j]
        n_f1, n_f2 = 0, 0
        f2_equiv = 0.0
    else:
        N, M = (100, 2000) if variant == "single_f2" else (50, 500)
        method = "lhs" if variant == "lhs_f1" else "surrogate_prior"
        opt_cfg = OptConfig(B=cfg["B"], n_pool=cfg["n_pool"], seed=seed, verbose=False,
                            acq="ei", polish=False)   # 与归档 mf-benchmark.json 一致
        res, _ = run_one(method, ProblemConfig(a=A, lamhat0=A, N=N, M=M), opt_cfg,
                         logger=lambda *a, **k: None)
        x_best = res.best_x
        # 成本按"实际用哪档"记：single_f2 全是 F2；mf_f1 / lhs_f1 都是 F1
        n_f1, n_f2 = (0, cfg["B"]) if variant == "single_f2" else (cfg["B"], 0)
        f2_equiv = n_f1 * cfg["ratio_f1"] + n_f2

    # 统一用 F2 复核
    prob_f2 = make_problem(a=A, lamhat0=A, N=100, M=2000)
    t90_f2 = float(prob_f2.evaluator(np.atleast_2d(x_best))[0])
    wall = time.perf_counter() - t0
    return dict(variant=variant, seed=seed, t90_f2=t90_f2,
                x=[float(v) for v in np.ravel(x_best)],
                n_f1=n_f1, n_f2=n_f2, f2_equiv=f2_equiv + 1.0,   # +1 次 F2 复核
                wall=wall)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--B", type=int, default=60)
    ap.add_argument("--n-pool", type=int, default=1000, dest="n_pool")
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--wait", type=int, default=600)
    ap.add_argument("--k-f2", type=int, default=5, dest="k_f2",
                    help="mixed_f1_f2 里用 F2 复核的 top-k")
    ap.add_argument("--out", default=_os.path.join(ROOT, "data", "mf-benchmark.json"))
    args = ap.parse_args(argv)

    from experiments.run_parallel import n_workers_ok
    nw, ncpu, used, _, _ = n_workers_ok(args.max_workers)
    print(f"[probe] {ncpu} 核，占用 {used:.0f} → worker {nw}", flush=True)
    waited = 0
    while nw < 1 and waited < args.wait:
        time.sleep(60); waited += 60
        nw, ncpu, used, _, _ = n_workers_ok(args.max_workers)
        print(f"[probe +{waited}s] 占用 {used:.0f} → worker {nw}", flush=True)
    if nw < 1:
        print("[abort] 系统繁忙")
        return 1

    # 实测 F1/F2 单次成本比（在父进程测，避免子进程重复）
    from core.physics import make_problem
    x = np.array([[18.0, 1.1, 2.4]])
    def t_one(N, M, k=3):
        p = make_problem(a=A, lamhat0=A, N=N, M=M)
        p.evaluator(x)
        t0 = time.perf_counter()
        for _ in range(k):
            p.evaluator(x)
        return (time.perf_counter() - t0) / k
    t2 = t_one(100, 2000)
    t1 = t_one(50, 500)
    ratio = t1 / t2
    print(f"[cost] F2 {t2*1e3:.0f} ms/次，F1 {t1*1e3:.0f} ms/次 → F1 = {ratio:.2f} F2", flush=True)

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfg = dict(B=args.B, n_pool=args.n_pool, ratio_f1=ratio, k_f2=args.k_f2)
    specs = [(v, s, cfg) for v in VARIANTS for s in seeds]
    print(f"[run] {len(VARIANTS)} 变体 × {len(seeds)} 种子 = {len(specs)} 次，{nw} 进程", flush=True)

    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(nw) as ex:
        for i, r in enumerate(ex.map(_job, specs, chunksize=1), 1):
            rows.append(r)
            print(f"  [{i:2d}/{len(specs)}] {r['variant']:14s} seed={r['seed']} "
                  f"t90_F2={r['t90_f2']:.4f}  cost={r['f2_equiv']:.1f}F2  ({time.perf_counter()-t0:.0f}s)",
                  flush=True)

    print("\n" + "=" * 76)
    print(f"{'variant':14s} {'median':>8s} {'best':>8s} {'worst':>8s} {'hit<=0.09':>10s} {'F2-equiv':>10s}")
    summ = {}
    for v in VARIANTS:
        sub = [r for r in rows if r["variant"] == v]
        vals = np.array([r["t90_f2"] for r in sub])
        cost = float(np.mean([r["f2_equiv"] for r in sub]))
        summ[v] = dict(median=float(np.median(vals)), best=float(vals.min()),
                       worst=float(vals.max()),
                       hit=float(np.mean(vals <= 0.09)), cost=cost,
                       values=[float(x) for x in vals])
        print(f"{v:14s} {np.median(vals):8.4f} {vals.min():8.4f} {vals.max():8.4f} "
              f"{np.mean(vals <= 0.09)*100:9.0f}% {cost:9.1f}")
    print("=" * 76)
    with open(args.out, "w") as fh:
        json.dump(dict(config=vars(args), cost_ratio_f1=ratio, summary=summ, rows=rows),
                  fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}\n总耗时 {time.perf_counter()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
