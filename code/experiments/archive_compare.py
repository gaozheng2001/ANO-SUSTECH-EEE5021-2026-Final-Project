#!/usr/bin/env python3
"""把 `compare-parallel.json`（9 方法 × 5 种子）归档成与 `sweep.py` 一致的 npz。

这样"方法对比"和"外参扫描"的绘图代码可以共用一套读取逻辑；λ(x) 由 best_x 重算（101 点）。

用法：
    python archive_compare.py                 # 读 data/compare-parallel.json
    python archive_compare.py --src data/xxx.json --out method-compare
"""
import argparse
import json
import os

import numpy as np

from core.config import Paths
from core.physics import lam_profile

from core.paths import PROJECT_ROOT as ROOT


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="data/compare-parallel.json")
    ap.add_argument("--out", default="method-compare")
    ap.add_argument("--k-top", type=int, default=10, dest="k_top")
    args = ap.parse_args(argv)

    src = os.path.join(ROOT, args.src)
    d = json.load(open(src))
    out_dir = os.path.join(ROOT, "data", "sweeps", args.out)
    os.makedirs(out_dir, exist_ok=True)

    cfg = d.get("config", {})
    a = float(cfg.get("a", 20.0))
    N = int(cfg.get("N", 100))
    xj = np.linspace(0.0, 1.0, N + 1)

    rows = []
    for r in d["rows"]:
        method, seed = r["method"], int(r["seed"])
        X = np.asarray(r["X"], float)
        F = np.asarray([np.inf if v is None else v for v in r["F"]], float)
        bsf = np.asarray(r["best_so_far"], float)
        b, k, phi = (float(v) for v in r["best_x"])
        order = np.argsort(np.where(np.isfinite(F), F, np.inf))[: args.k_top]
        tag = f"{method}-s{seed}"
        path = os.path.join(out_dir, f"{tag}.npz")
        np.savez_compressed(
            path,
            axis=np.array("method"), value=np.array(0.0), method=np.array(method),
            config=np.array([a, N, 0.0, 0.0, 1.0, len(F), 0.0, 0.0, seed], float),
            X=X, F=F, best_so_far=bsf,
            X_init=X[:12], F_init=F[:12],
            topk_X=X[order], topk_F=F[order],
            lam_x=xj, lam_best=lam_profile(a, b, k, phi, xj),
            best_x=np.asarray([b, k, phi]), best_f=np.array(float(r["best_f"])),
            wall=np.array(0.0),
        )
        rows.append(dict(method=method, seed=seed, best_f=float(r["best_f"]), tag=tag, path=path))

    with open(os.path.join(out_dir, "index.json"), "w") as fh:
        json.dump(dict(source=args.src, config=cfg, rows=rows), fh, ensure_ascii=False, indent=1)
    print(f"归档 {len(rows)} 个 (method, seed) → {out_dir}")


if __name__ == "__main__":
    main()
