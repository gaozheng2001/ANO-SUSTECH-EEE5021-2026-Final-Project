#!/usr/bin/env python3
"""单流程自检：预算 / 无重复评估 / 物理约束 / 可复现 / trace 完整性 / 各方法可跑。

只跑**小预算单流程**（B=13–14，n_pool=300），不跑任何扫描——用于每次改完优化代码后的回归。

用法：
    python tests/verify_opt.py            # 全跑（约 8–12 min）
    python tests/verify_opt.py --quick    # 只跑预算/约束/trace（约 1 min）
"""
import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from core.config import OptConfig, ProblemConfig
from opt.runner import run_one
from core.physics import lam_profile

A = 20.0
NPOOL = 300
METHODS = ["surrogate_prior", "surrogate_noprior", "surrogate_rbf", "surrogate_poly",
           "prior_only", "lhs", "random", "de"]

_fails = []


def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    if not cond:
        _fails.append(name)
    return cond


def run(method, B=14, seed=0):
    cfg = OptConfig(B=B, n_pool=NPOOL, seed=seed, verbose=False, acq="ei", polish=False)
    res, prob = run_one(method, ProblemConfig(a=A, lamhat0=A), cfg, logger=lambda *a, **k: None)
    return res, prob


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()

    print("=== 1. 预算 / 无重复 / 物理约束 / trace（surrogate_prior, B=14）===")
    res, prob = run("surrogate_prior", B=14)
    check("预算 n_eval == B", res.n_eval == 14, f"(n_eval={res.n_eval})")
    check("X 全部有限", bool(np.all(np.isfinite(res.X))), f"({len(res.X)} 点)")

    dup = 0
    for i in range(len(res.X)):
        for j in range(i):
            if np.linalg.norm(res.X[i] - res.X[j]) < 1e-6:
                dup += 1
    check("无重复评估", dup == 0, f"(重复 {dup} 对)")

    xj = np.linspace(0, 1, int(prob.p.N) + 1)
    bad_lam = 0
    for i, x in enumerate(res.X):
        if np.isfinite(res.F[i]):
            lam = lam_profile(A, x[0], x[1], x[2], xj)
            if lam.min() < 0:
                bad_lam += 1
    check("可行点的 λmin ≥ 0", bad_lam == 0, f"(违反 {bad_lam} 个)")

    stages = [t["stage"] for t in res.trace]
    check("trace 首项是 init", stages[0] == "init", f"(首项 {stages[0]})")
    check("trace 轮数 == B - n_init + 1", len(res.trace) == 14 - 12 + 1, f"({len(res.trace)})")
    acq_rec = [t for t in res.trace if t["stage"] == "acq"]
    check("acq 记录含 acq_max/n_starts",
          all(("acq_max" in t and "n_starts" in t) for t in acq_rec), f"({len(acq_rec)} 条)")
    check("acq_max 非负", all(t["acq_max"] >= 0 for t in acq_rec))
    check("n_starts ≤ 5", all(t["n_starts"] <= 5 for t in acq_rec),
          f"({[t['n_starts'] for t in acq_rec]})")

    if args.quick:
        print("\nquick 模式：跳过可复现与方法遍历")
    else:
        print("\n=== 2. 可复现（同 seed 两次）===")
        res2, _ = run("surrogate_prior", B=14, seed=0)
        same = np.allclose(res.X, res2.X) and abs(res.best_f - res2.best_f) < 1e-12
        check("同 seed 结果一致", same,
              f"(best {res.best_f:.4f} vs {res2.best_f:.4f})")

        print("\n=== 3. 各方法可跑（B=13）===")
        for m in METHODS:
            try:
                r, _ = run(m, B=13)
                check(f"{m}", r.n_eval == 13 and (np.isfinite(r.best_f) or np.isinf(r.best_f)),
                      f"best={r.best_f:.4f}")
            except Exception as e:
                check(f"{m}", False, f"异常 {type(e).__name__}: {e}")

    print("\n" + ("全部通过" if not _fails else f"失败 {len(_fails)} 项: {_fails}"))
    return 1 if _fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
