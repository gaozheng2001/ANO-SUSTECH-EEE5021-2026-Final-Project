#!/usr/bin/env python3
"""按系统当前占用自动定并行度，跑「多方法 × 多种子」对比。

约定（本项目资源规则）
----------------------
1. 我们自己的并行总占用 **不超过系统总量的 50%**；
2. 跑之前先探测，按
   `可用 = min(50%×N, N − 别人占用 − 15%×N)` 取额度（15% 给系统留余量，
   别人的占用**不从我们的 50% 预算里扣**）；
3. 每个 worker 强制单线程 BLAS（OMP/MKL/OPENBLAS = 1），否则
   N 进程 × N_blas 线程 = 上万个线程，load average 直接上千（踩过）。

用法
----
    python run_parallel.py                       # 默认 9 方法 × 5 种子
    python run_parallel.py --max-workers 12 --wait 0   # 不等待，直接按可用额度跑
    python run_parallel.py --methods surrogate_prior,surrogate_noprior --seeds 0,1
"""
import os

# 必须在 import numpy 之前设好：子进程是 fork 出来的，会继承这些变量
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import json
import os as _os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np


def cpu_usage():
    """读 /proc/stat 估瞬时 CPU 占用率（1 s 采样，开销可忽略）。"""
    def snap():
        with open("/proc/stat") as f:
            v = [int(x) for x in f.readline().split()[1:]]
        return v[3] + v[4], sum(v)          # idle+iowait, total
    i0, t0 = snap()
    time.sleep(1.0)
    i1, t1 = snap()
    return 1.0 - (i1 - i0) / max(t1 - t0, 1)


def n_workers_ok(max_workers=32, share=0.5, reserve=0.15, headroom=0.9):
    """可用 worker 数 = min(50%×N, N − 占用 − reserve×N) × headroom。

    口径（用户定）：50% 是**我们的上限**，别人的占用不该吃掉我们的预算；
    只需要保证「别人占用的 + 15% 预留 + 我们的 worker」不超过系统总量。
    """
    n = _os.cpu_count() or 1
    used = cpu_usage() * n              # 系统总占用（启动前≈别人占用）
    cap_share = share * n               # 硬上限：我们不超 50%
    cap_system = n - used - reserve * n  # 别人 + 预留之后剩的
    free = max(0.0, min(cap_share, cap_system))
    return max(0, min(max_workers, int(free * headroom))), n, used, cap_share, cap_system


def _job(spec):
    """子进程任务：单点 run_one，返回精简结果。"""
    method, seed, kwargs = spec
    from core.config import ProblemConfig, OptConfig
    from opt.runner import run_one
    kw = dict(kwargs)
    # 先把所有 OptConfig 字段取出来，剩下的才给 ProblemConfig
    B = kw.pop("B", 60)
    n_pool = kw.pop("n_pool", 1000)
    n_init = kw.pop("n_init", 12)
    local_opt = kw.pop("local_opt", "lbfgsb")
    polish = kw.pop("polish", False)
    acq = kw.pop("acq", "ei")
    phi_c = kw.pop("phi_circular", True)
    dedup = kw.pop("dedup_starts", True)
    cons = kw.pop("constrained_ei", True)
    kw["lamhat0"] = kw["a"]             # 控制器只知均值；漏了它 a≠20 时先验就错了（对齐 sweep.py）
    prob_cfg = ProblemConfig(**kw)
    opt_cfg = OptConfig(B=B, n_init=n_init, n_pool=n_pool, seed=seed, verbose=False,
                        phi_circular=phi_c, dedup_starts=dedup,
                        constrained_ei=cons, local_opt=local_opt, polish=polish, acq=acq)
    res, _ = run_one(method, prob_cfg, opt_cfg, logger=lambda *a, **k: None)
    return dict(method=method, seed=seed, best_f=float(res.best_f),
                best_x=[float(v) for v in res.best_x], n_eval=int(res.n_eval),
                best_so_far=[float(v) for v in res.best_so_far],
                X=[[float(v) for v in x] for x in res.X],
                F=[float(v) if np.isfinite(v) else None for v in res.F])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods",
                    default="surrogate_prior,surrogate_noprior,surrogate_rbf,"
                            "rbf_noprior,surrogate_poly,prior_only,lhs,random,de")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--a", type=float, default=20.0)
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--M", type=int, default=2000)
    ap.add_argument("--B", type=int, default=60)
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--n-pool", type=int, default=1000, dest="n_pool")
    ap.add_argument("--n-init", type=int, default=12, dest="n_init")
    ap.add_argument("--local-opt", default="lbfgsb", choices=["lbfgsb", "grid"], dest="local_opt")
    ap.add_argument("--polish", action="store_true", default=False)
    ap.add_argument("--acq", default="ei", choices=["ei", "pi", "exploit", "ucb"])
    ap.add_argument("--no-constrained", action="store_false", dest="constrained_ei", default=True)
    ap.add_argument("--wait", type=int, default=1800,
                    help="无可用核时最多等多少秒（每 60 s 重探）")
    ap.add_argument("--out", default="")
    args = ap.parse_args(argv)

    nw, ncpu, used, cap_share, cap_system = n_workers_ok(args.max_workers)
    print(f"[probe] {ncpu} 核：占用 {used:.0f} 核；50% 上限 {cap_share:.0f} 核，"
          f"扣别人+15% 预留后 {cap_system:.0f} 核 → 可用 worker {nw}", flush=True)
    waited = 0
    while nw < 1 and waited < args.wait:
        time.sleep(60)
        waited += 60
        nw, ncpu, used, cap_share, cap_system = n_workers_ok(args.max_workers)
        print(f"[probe +{waited}s] 占用 {used:.0f} 核（扣预留后 {cap_system:.0f}）→ 可用 worker {nw}",
              flush=True)
    if nw < 1:
        print("[abort] 系统仍然繁忙，未启动（遵守 ≤50% 预算）", flush=True)
        return 1

    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    base = dict(a=args.a, N=args.N, M=args.M, B=args.B, n_pool=args.n_pool,
                n_init=args.n_init, local_opt=args.local_opt, polish=args.polish,
                acq=args.acq, constrained_ei=args.constrained_ei)
    specs = [(m, s, dict(base)) for m in methods for s in seeds]
    print(f"[run] {len(methods)} 方法 × {len(seeds)} 种子 = {len(specs)} 次，{nw} 进程并行",
          flush=True)

    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(nw) as ex:
        for i, r in enumerate(ex.map(_job, specs, chunksize=1), 1):
            rows.append(r)
            print(f"  [{i:2d}/{len(specs)}] {r['method']:18s} seed={r['seed']}  "
                  f"best={r['best_f']:.4f}  ({time.perf_counter()-t0:.0f}s)", flush=True)

    # 汇总
    summ = {}
    for m in methods:
        v = [r["best_f"] for r in rows if r["method"] == m]
        summ[m] = dict(n=len(v), median=float(np.median(v)), best=float(np.min(v)),
                       worst=float(np.max(v)), all=[float(x) for x in v])
    print("\n" + "=" * 66)
    print(f"{'method':20s} {'median':>8s} {'best':>8s} {'worst':>8s}")
    for m in sorted(summ, key=lambda k: summ[k]["median"]):
        s = summ[m]
        print(f"{m:20s} {s['median']:8.4f} {s['best']:8.4f} {s['worst']:8.4f}  (n={s['n']})")
    print("=" * 66)

    out = args.out or _os.path.join(_os.path.dirname(_os.path.abspath(__file__)),
                                    "..", "data", "compare-parallel.json")
    with open(out, "w") as fh:
        json.dump(dict(config=vars(args), summary=summ, rows=rows), fh,
                  ensure_ascii=False, indent=1)
    print(f"\n结果: {out}\n总耗时 {time.perf_counter()-t0:.0f}s")


if __name__ == "__main__":
    raise SystemExit(main())
