#!/usr/bin/env python3
"""改进项消融：φ 周期编码（m1/N2）与 EI 起点去重（N5）各自值多少。

设计：固定外参 a=20、B=60、n_pool=1000、surrogate_prior，只翻转两个开关，
每个变体跑 5 个种子。所有运行都是**单流程**，不做外参扫描。

用法：
    python ablation.py                    # 4 变体 × 5 种子（默认）
    python ablation.py --seeds 0,1,2 --B 40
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

VARIANTS = [
    dict(name="baseline",   phi_circular=True,  dedup_starts=True),
    dict(name="no_circular", phi_circular=False, dedup_starts=True),
    dict(name="no_dedup",   phi_circular=True,  dedup_starts=False),
    dict(name="both_off",   phi_circular=False, dedup_starts=False),
    dict(name="no_constrained", phi_circular=True, dedup_starts=True, constrained_ei=False),
]


def _job(spec):
    var, seed, cfg_kw = spec
    from core.config import OptConfig, ProblemConfig
    from opt.runner import run_one
    prob_cfg = ProblemConfig(a=cfg_kw["a"], lamhat0=cfg_kw["a"])
    opt_cfg = OptConfig(B=cfg_kw["B"], n_pool=cfg_kw["n_pool"], seed=seed, verbose=False,
                        phi_circular=var["phi_circular"], dedup_starts=var["dedup_starts"],
                        constrained_ei=var.get("constrained_ei", True),
                        acq="ei", polish=False)     # 消融基线：EI + 无 polish（与归档 ablation.json 一致）
    res, _ = run_one("surrogate_prior", prob_cfg, opt_cfg, logger=lambda *a, **k: None)
    return dict(variant=var["name"], seed=seed, best_f=float(res.best_f),
                best_x=[float(v) for v in res.best_x])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--a", type=float, default=20.0)
    ap.add_argument("--B", type=int, default=60)
    ap.add_argument("--n-pool", type=int, default=1000, dest="n_pool")
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--wait", type=int, default=900)
    ap.add_argument("--out", default=_os.path.join(ROOT, "data", "ablation.json"))
    args = ap.parse_args(argv)

    from experiments.run_parallel import n_workers_ok
    nw, ncpu, used, cap_share, cap_system = n_workers_ok(args.max_workers)
    print(f"[probe] {ncpu} 核：占用 {used:.0f}；可用 worker {nw}", flush=True)
    waited = 0
    while nw < 1 and waited < args.wait:
        time.sleep(60); waited += 60
        nw, ncpu, used, cap_share, cap_system = n_workers_ok(args.max_workers)
        print(f"[probe +{waited}s] 占用 {used:.0f} → worker {nw}", flush=True)
    if nw < 1:
        print("[abort] 系统繁忙")
        return 1

    seeds = [int(s) for s in args.seeds.split(",") if s.strip()]
    cfg_kw = dict(a=args.a, B=args.B, n_pool=args.n_pool)
    specs = [(v, s, cfg_kw) for v in VARIANTS for s in seeds]
    print(f"[run] {len(VARIANTS)} 变体 × {len(seeds)} 种子 = {len(specs)} 次，{nw} 进程", flush=True)

    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(nw) as ex:
        for i, r in enumerate(ex.map(_job, specs, chunksize=1), 1):
            rows.append(r)
            print(f"  [{i:2d}/{len(specs)}] {r['variant']:12s} seed={r['seed']} "
                  f"best={r['best_f']:.4f}  ({time.perf_counter()-t0:.0f}s)", flush=True)

    print("\n" + "=" * 64)
    print(f"{'variant':14s} {'median':>8s} {'best':>8s} {'worst':>8s}   values")
    summ = {}
    for v in VARIANTS:
        vals = sorted(r["best_f"] for r in rows if r["variant"] == v["name"])
        summ[v["name"]] = dict(median=float(np.median(vals)), best=float(min(vals)),
                               worst=float(max(vals)), values=[float(x) for x in vals])
        print(f"{v['name']:14s} {np.median(vals):8.4f} {min(vals):8.4f} {max(vals):8.4f}   "
              f"{[round(x, 4) for x in vals]}")
    base = summ["baseline"]["median"]
    print("\n相对 baseline 的中位数变化：")
    for k, s in summ.items():
        if k != "baseline":
            print(f"  {k:14s} {(s['median'] - base) / base * 100:+.1f}%")

    with open(args.out, "w") as fh:
        json.dump(dict(config=vars(args), variants=VARIANTS, summary=summ, rows=rows),
                  fh, ensure_ascii=False, indent=1)
    print(f"\n结果: {args.out}\n总耗时 {time.perf_counter()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
