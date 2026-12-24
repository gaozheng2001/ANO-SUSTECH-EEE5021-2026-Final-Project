#!/usr/bin/env python3
"""优化主流程的子命令（由 code/main.py 调用，也可 `python -m opt.cli ...`）。

用法示例（在 code/ 下）
--------
  python main.py flow --a 20 --B 60 --seed 0
  python main.py verify 12 1.234 2.36 --a 20
  python main.py compare --methods surrogate_prior,lhs,random --seeds 0,1,2 --B 60
  python main.py scan --a-list 15,20,25,30 --B 60
  python main.py sensitivity --a 20
"""
import argparse
import os
import sys

from core.paths import MPLCONFIG_DIR, PROJECT_ROOT

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

from core.config import ProblemConfig, OptConfig, Paths, FINAL_METHOD, FINAL_ACQ, FINAL_POLISH
from opt.runner import run_one, run_sweep, save_runs
from core.plotting import plot_flow, plot_compare
from core.io_utils import open_log, Tee
import numpy as np

ROOT = str(PROJECT_ROOT)


def _setup(args, tag):
    paths = Paths(root=ROOT)
    fh, logp = open_log(paths, tag)
    sys.stdout = Tee(fh)
    prob_cfg = ProblemConfig(a=args.a, lamhat0=args.lamhat0, gamma=args.gamma,
                             N=args.N, T=args.T, M=args.M)
    opt_cfg = OptConfig(B=args.B, n_init=args.n_init, n_pool=args.n_pool, seed=args.seed,
                        verbose=args.verbose, acq=args.acq, polish=args.polish)
    print(f"# {tag}  a={args.a} lamhat0={args.lamhat0} gamma={args.gamma} "
          f"N={args.N} M={args.M} T={args.T} B={args.B} seed={args.seed}")
    print(f"# data={paths.data}\n# figures={paths.figures}\n# logs={paths.logs}\n")
    return paths, prob_cfg, opt_cfg, fh, logp


def cmd_flow(args):
    paths, prob_cfg, opt_cfg, fh, logp = _setup(args, "flow")
    try:
        res, prob = run_one(args.method, prob_cfg, opt_cfg)
        print(f"\n=== 最优 ===\n{res.summary()}")
        b, k, ph = res.best_x
        t90_hi, info = prob.verify(res.best_x)
        rel = abs(t90_hi - res.best_f) / max(res.best_f, 1e-12) * 100
        print(f"高保真复核 (N=200,M=4000): t90={t90_hi:.4f} s  (相对主保真 {rel:.2f}%)  "
              f"Umax={info['Umax']:.3f}")
        p = plot_flow(res, prob_cfg, paths)
        save_runs(paths, f"flow-{prob_cfg.a}-s{opt_cfg.seed}", [res], prob_cfg, opt_cfg)
        print(f"\n图: {p}\n日志: {logp}")
    finally:
        sys.stdout = sys.__stdout__; fh.close()


def cmd_verify(args):
    paths, prob_cfg, opt_cfg, fh, logp = _setup(args, "verify")
    try:
        from core.physics import make_problem
        prob = make_problem(**vars(prob_cfg))
        x = np.array([args.b, args.k, args.phi])
        t90, info = prob.verify(x, N_hi=args.N_hi, M_hi=args.M_hi)
        print(f"b={x[0]} k={x[1]} phi={x[2]}  ->  t90={t90:.4f} s  Umax={info['Umax']:.3f}")
    finally:
        sys.stdout = sys.__stdout__; fh.close()


def cmd_compare(args):
    paths, prob_cfg, opt_cfg, fh, logp = _setup(args, "compare")
    try:
        methods = args.methods.split(",")
        seeds = [int(s) for s in args.seeds.split(",")]
        out = {}
        for m in methods:
            runs = run_sweep(m, prob_cfg, opt_cfg, seeds)
            out[m] = [r.best_so_far for r in runs]
            save_runs(paths, f"cmp-{prob_cfg.a}-{m}", runs, prob_cfg, opt_cfg)
            fin = [r.best_f for r in runs]
            print(f"  {m:20s} median={np.median(fin):.4f}  best={min(fin):.4f}  worst={max(fin):.4f}")
        p = plot_compare(out, paths, name=f"fig_compare-a{prob_cfg.a:g}",
                         ref=args.ref if args.ref > 0 else None)
        print(f"\n对比图: {p}\n日志: {logp}")
    finally:
        sys.stdout = sys.__stdout__; fh.close()


def cmd_scan(args):
    paths, prob_cfg, opt_cfg, fh, logp = _setup(args, "scan")
    try:
        rows = []
        for a in [float(s) for s in args.a_list.split(",")]:
            pc = ProblemConfig(**{**vars(prob_cfg), "a": a, "lamhat0": a})
            print(f"\n=== a={a} ===")
            res, prob = run_one(args.method, pc, opt_cfg)
            b, k, ph = res.best_x
            t90_hi, _ = prob.verify(res.best_x)
            rows.append((a, b, k, ph, res.best_f, t90_hi))
            print(f"  {res.summary()}   hi-fi={t90_hi:.4f}")
        print(f"\n{'a':>6} {'b*':>7} {'k*':>6} {'phi*':>7} {'t90*':>8} {'hi-fi':>8}")
        for r in rows:
            print(f"{r[0]:6.1f} {r[1]:7.3f} {r[2]:6.3f} {r[3]:7.3f} {r[4]:8.4f} {r[5]:8.4f}")
        np.save(os.path.join(paths.data, "scan_a.npy"), np.array(rows))
        from core.io_utils import save_json
        save_json(paths, "scan-summary",
                  dict(method=args.method, a_list=[r[0] for r in rows],
                       best=[dict(a=r[0], b=r[1], k=r[2], phi=r[3],
                                  t90=r[4], t90_hifi=r[5]) for r in rows]))
        print(f"\n日志: {logp}")
    finally:
        sys.stdout = sys.__stdout__; fh.close()


def cmd_sensitivity(args):
    """相位公差窗口 + γ 敏感性（都是"固定最优形状后的一维扫描"）。"""
    paths, prob_cfg, opt_cfg, fh, logp = _setup(args, "sensitivity")
    try:
        from core.physics import make_problem
        from opt.sensitivity import phase_tolerance, gamma_sensitivity
        from core.io_utils import save_json
        prob = make_problem(**vars(prob_cfg))
        # 若未给 b/k/phi，先用当前 model 找一次最优点
        if args.b is None:
            res, prob = run_one(args.method, prob_cfg, opt_cfg)
            b, k, ph = res.best_x
            print(f"\n(自动取最优 b={b:.3f} k={k:.3f} phi={ph:.3f}, t90={res.best_f:.4f})")
        else:
            b, k, ph = args.b, args.k, args.phi
        print(f"\n=== 相位公差（固定 b={b:.3f}, k={k:.3f}）===")
        pt = phase_tolerance(prob, b, k, n=args.n_phase)
        print(f"  最优 phi={pt['best_phi']:.3f}  t90={pt['t90_min']:.4f}")
        print(f"  公差窗口 {pt['window'][0]:.3f}~{pt['window'][1]:.3f} rad "
              f"(宽 {pt['width_deg']:.1f} deg), 可行相位占比 {pt['feasible_frac']*100:.0f}%")
        print(f"\n=== gamma 敏感性（形状固定）===")
        gs = gamma_sensitivity(prob_cfg, b, k, ph, gammas=tuple(args.gammas))
        for r in gs:
            print(f"  gamma={r['gamma']:6.2f}  t90={r['t90']:.4f}  Umax={r['Umax']:.3f}")
        spread = max(r["t90"] for r in gs) / max(min(r["t90"] for r in gs), 1e-12) - 1
        print(f"  → 相对变化 {spread*100:.1f}%")
        save_json(paths, "sensitivity", dict(phase=pt, gamma=gs,
                                             b=b, k=k, phi=ph, a=prob_cfg.a))
    finally:
        sys.stdout = sys.__stdout__; fh.close()


def build_parser():
    p = argparse.ArgumentParser(description="ReactorGainOpt: 装填形状的代理辅助优化",
                                formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    common = dict()
    def add_common(sp):
        sp.add_argument("--a", type=float, default=20.0, help="平均反应速率")
        sp.add_argument("--lamhat0", type=float, default=None, help="控制器先验（默认 = a）")
        sp.add_argument("--gamma", type=float, default=1.0)
        sp.add_argument("--N", type=int, default=100)
        sp.add_argument("--T", type=float, default=2.0)
        sp.add_argument("--M", type=int, default=2000)
        sp.add_argument("--B", type=int, default=60, help="真仿真预算")
        sp.add_argument("--n-init", type=int, default=12, dest="n_init")
        sp.add_argument("--n-pool", type=int, default=1000, dest="n_pool")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--acq", default=FINAL_ACQ, choices=["ei", "pi", "exploit", "ucb"],
                        help="采集函数（默认 pi = 最终主流程；消融用 ei）")
        sp.add_argument("--polish", action=argparse.BooleanOptionalAction, default=FINAL_POLISH,
                        help="代理上模式搜索精修（默认开 = 最终主流程；消融用 --no-polish）")
        sp.add_argument("--verbose", action="store_true", default=True)

    sp = sub.add_parser("flow", help="跑通全流程（单一方法）")
    add_common(sp)
    sp.add_argument("--method", default=FINAL_METHOD)
    sp.set_defaults(func=cmd_flow)

    sp = sub.add_parser("verify", help="高保真复核给定 (b,k,phi)")
    add_common(sp)
    sp.add_argument("b", type=float); sp.add_argument("k", type=float); sp.add_argument("phi", type=float)
    sp.add_argument("--N-hi", type=int, default=200, dest="N_hi")
    sp.add_argument("--M-hi", type=int, default=4000, dest="M_hi")
    sp.set_defaults(func=cmd_verify)

    sp = sub.add_parser("compare", help="多方法 × 多种子对比")
    add_common(sp)
    sp.add_argument("--methods", default="surrogate_prior_top,lhs,random")
    sp.add_argument("--seeds", default="0,1,2")
    sp.add_argument("--ref", type=float, default=0.0, help="网格最优参考线（>0 才画）")
    sp.set_defaults(func=cmd_compare)

    sp = sub.add_parser("sensitivity", help="相位公差窗口 + γ 敏感性")
    add_common(sp)
    sp.add_argument("--method", default=FINAL_METHOD)
    sp.add_argument("--b", type=float, default=None)
    sp.add_argument("--k", type=float, default=None)
    sp.add_argument("--phi", type=float, default=None)
    sp.add_argument("--n-phase", type=int, default=24, dest="n_phase")
    sp.add_argument("--gammas", type=float, nargs="+", default=[0.1, 0.3, 1.0, 3.0, 10.0])
    sp.set_defaults(func=cmd_sensitivity)

    sp = sub.add_parser("scan", help="多 a 档扫描")
    add_common(sp)
    sp.add_argument("--a-list", default="15,20,25,30", dest="a_list")
    sp.add_argument("--method", default=FINAL_METHOD)
    sp.set_defaults(func=cmd_scan)

    return p


def main(argv=None):
    args = build_parser().parse_args(argv)
    if getattr(args, "lamhat0", None) is None:
        args.lamhat0 = args.a                    # 默认：控制器只知均值
    return args.func(args) or 0


if __name__ == "__main__":
    raise SystemExit(main())
