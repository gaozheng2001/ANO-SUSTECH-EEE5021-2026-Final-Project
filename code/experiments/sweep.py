#!/usr/bin/env python3
"""三组外参扫描（a / N / γ）——对每一档**独立跑完整优化流程**，并把全部中间数据存档。

为什么要存档：动画/图表以后会反复改，而一次完整流程要 60 次真仿真（约 1.6 min）。
所有数据落 `data/sweeps/<scan>/`，绘图脚本只读 npz，**不需要重跑优化**。

每个 npz 里存了画动画需要的全部东西：
    X_init / F_init   初始采样点（前 n_init 个真仿真，圆形）
    X / F             全部评估点（按评估顺序；可用于回放搜索过程）
    best_so_far       每步之后的最好值
    topk_X / topk_F   按 t90 排序的前 k 个（方形）
    lam_x / lam_best  最优 λ(x) 的 101 点形状（二维波形，每帧一个外参）
    config / best_x / best_f / wall

用法（资源规则：先探测，≤50% 预算，worker 单线程 BLAS）：
    python sweep.py --axis a     --values 5:45:1     --out a-scan     --n-pool 1000
    python sweep.py --axis N     --values 50,100,200 --out N-scan
    python sweep.py --axis gamma --values 0.1,0.3,1,3,10 --out gamma-scan
"""
import os

# 单线程 BLAS（子进程 fork 继承）；放在 import numpy 之前
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse
import glob
import json
import os as _os
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from core.paths import PROJECT_ROOT as ROOT


def parse_values(text):
    """支持 '5:45:1' 范围与 '50,100,200' 列表。"""
    out = []
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" in part:
            lo, hi, step = part.split(":")
            out += list(np.arange(float(lo), float(hi) + 1e-9, float(step)))
        else:
            out.append(float(part))
    return out


def _case(spec):
    """一个外参档 = 一次完整优化流程 + 落盘。"""
    axis, value, base = spec
    from core.config import ProblemConfig, OptConfig
    from opt.runner import run_one
    from core.physics import lam_profile

    pc = dict(base["problem"])
    if axis == "a":
        pc["a"] = value
        pc["lamhat0"] = value          # 控制器只知均值；漏了它 a≠20 时先验就错了
    elif axis == "N":
        pc["N"] = int(value)
        pc["M"] = int(round(value * value / 5))   # 保持 dt/h^2 = 10
    elif axis == "gamma":
        pc["gamma"] = value
    else:
        raise ValueError(axis)

    prob_cfg = ProblemConfig(**pc)
    from core.config import FINAL_ACQ, FINAL_POLISH
    opt_cfg = OptConfig(B=base["B"], n_init=base["n_init"], n_pool=base["n_pool"],
                        seed=base["seed"], verbose=False,
                        acq=base.get("acq", FINAL_ACQ), polish=base.get("polish", FINAL_POLISH),
                        constrained_ei=base.get("constrained_ei", True))
    t0 = time.perf_counter()
    res, prob = run_one(base["method"], prob_cfg, opt_cfg, logger=lambda *a, **k: None)
    wall = time.perf_counter() - t0

    F = np.asarray(res.F, float)
    order = np.argsort(np.where(np.isfinite(F), F, np.inf))[: base["k_top"]]
    xj = np.linspace(0.0, 1.0, prob_cfg.N + 1)
    b, k, phi = (float(v) for v in res.best_x)
    lam_best = lam_profile(prob_cfg.a, b, k, phi, xj)

    tag = f"{axis}{value:g}"
    path = _os.path.join(base["out_dir"], f"{tag}.npz")
    np.savez_compressed(
        path,
        axis=np.array(axis), value=np.array(value),
        config=np.array([prob_cfg.a, prob_cfg.N, prob_cfg.M, prob_cfg.T, prob_cfg.gamma,
                         base["B"], base["n_init"], base["n_pool"], base["seed"]], float),
        X=np.asarray(res.X, float), F=F, best_so_far=np.asarray(res.best_so_far, float),
        X_init=np.asarray(res.X[: base["n_init"]], float),
        F_init=F[: base["n_init"]],
        topk_X=np.asarray(res.X[order], float), topk_F=F[order],
        lam_x=xj, lam_best=lam_best, best_x=np.asarray(res.best_x, float),
        best_f=np.array(float(res.best_f)), wall=np.array(wall),
    )
    return dict(axis=axis, value=float(value), tag=tag, best_f=float(res.best_f),
                best_x=[b, k, phi], wall=wall, n_eval=int(res.n_eval), path=path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--axis", choices=["a", "N", "gamma"], required=True)
    ap.add_argument("--values", required=True, help="如 5:45:1 或 50,100,200")
    ap.add_argument("--out", required=True, help="data/sweeps/<out>/")
    ap.add_argument("--a", type=float, default=20.0, help="非 a 轴时固定用的 a")
    ap.add_argument("--N", type=int, default=100)
    ap.add_argument("--gamma", type=float, default=1.0)
    ap.add_argument("--B", type=int, default=60)
    ap.add_argument("--n-init", type=int, default=12, dest="n_init")
    ap.add_argument("--n-pool", type=int, default=1000, dest="n_pool")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--k-top", type=int, default=10, dest="k_top")
    from core.config import FINAL_METHOD, FINAL_ACQ, FINAL_POLISH
    ap.add_argument("--method", default=FINAL_METHOD)
    ap.add_argument("--acq", default=FINAL_ACQ, choices=["ei", "pi", "exploit", "ucb"])
    ap.add_argument("--polish", action=argparse.BooleanOptionalAction, default=FINAL_POLISH)
    ap.add_argument("--no-constrained", action="store_false", dest="constrained_ei", default=True)
    ap.add_argument("--max-workers", type=int, default=8)
    ap.add_argument("--wait", type=int, default=1200)
    args = ap.parse_args(argv)

    out_dir = _os.path.join(ROOT, "data", "sweeps", args.out)
    _os.makedirs(out_dir, exist_ok=True)

    from experiments.run_parallel import n_workers_ok
    nw, ncpu, used, cap_share, cap_system = n_workers_ok(args.max_workers)
    print(f"[probe] {ncpu} 核：占用 {used:.0f}；50% 上限 {cap_share:.0f}，扣预留后 {cap_system:.0f} → worker {nw}",
          flush=True)
    waited = 0
    while nw < 1 and waited < args.wait:
        time.sleep(60); waited += 60
        nw, ncpu, used, cap_share, cap_system = n_workers_ok(args.max_workers)
        print(f"[probe +{waited}s] 占用 {used:.0f} → worker {nw}", flush=True)
    if nw < 1:
        print("[abort] 系统繁忙，未启动（遵守 ≤50% 预算）", flush=True)
        return 1

    values = parse_values(args.values)
    base = dict(problem=dict(a=args.a, N=args.N, gamma=args.gamma),
                B=args.B, n_init=args.n_init, n_pool=args.n_pool,
                seed=args.seed, k_top=args.k_top, method=args.method, out_dir=out_dir,
                acq=args.acq, polish=args.polish, constrained_ei=args.constrained_ei)
    specs = [(args.axis, v, base) for v in values]
    print(f"[run] {args.axis}-scan: {len(specs)} 档 × B={args.B} × n_pool={args.n_pool}，{nw} 进程",
          flush=True)

    t0 = time.perf_counter()
    rows = []
    with ProcessPoolExecutor(nw) as ex:
        for i, r in enumerate(ex.map(_case, specs, chunksize=1), 1):
            rows.append(r)
            print(f"  [{i:2d}/{len(specs)}] {r['tag']:8s} best={r['best_f']:.4f} "
                  f"({r['wall']:.0f}s)  累计 {time.perf_counter()-t0:.0f}s", flush=True)

    idx_path = _os.path.join(out_dir, "index.json")
    with open(idx_path, "w") as fh:
        json.dump(dict(axis=args.axis, config=vars(args), rows=rows), fh, ensure_ascii=False, indent=1)
    print(f"\n完成 {len(rows)} 档 → {out_dir}（index.json + {len(rows)} 个 npz）", flush=True)
    print(f"总耗时 {time.perf_counter()-t0:.0f}s")
    # 顺手打印一张表（best_f 随外参变化）
    print(f"\n{'value':>8s} {'best_f':>8s} {'b*':>7s} {'k*':>6s} {'phi*':>6s} {'wall':>6s}")
    for r in rows:
        print(f"{r['value']:8.4g} {r['best_f']:8.4f} {r['best_x'][0]:7.3f} "
              f"{r['best_x'][1]:6.3f} {r['best_x'][2]:6.3f} {r['wall']:6.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
