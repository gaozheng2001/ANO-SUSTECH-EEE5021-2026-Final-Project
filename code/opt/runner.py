"""对 framework.opt 的包装：不同方法 / 不同种子 / 不同 a 档的实验编排。"""
import numpy as np
from core.config import OptConfig
from opt.framework import opt
from opt.baselines import BASELINES
from opt.strategies import (LHSDesign, LHSFilteredDesign, PriorTopDesign, GPResidual,
                        RBFResidual, PolySurrogate, PriorOnly, ei_constrained)
from core.physics import make_problem
from core.io_utils import save_npz, save_json


def make_method(name, prob_cfg, opt_cfg=None):
    """方法名 → (evaluator, prior_fn, design, surrogate, acq_fn)。

    对比不同方法时只需在这里注册新组合，opt() 与 main.py 不动。
    """
    prob = make_problem(**vars(prob_cfg))
    if name in BASELINES:
        return None                      # 基线走 baselines.run_*
    if opt_cfg is not None:
        from opt.strategies import set_phi_circular
        set_phi_circular(getattr(opt_cfg, "phi_circular", True))

    table = {
        "surrogate_prior":   (LHSFilteredDesign(), GPResidual(use_prior=True),  ei_constrained),
        "surrogate_prior_top": (PriorTopDesign(),  GPResidual(use_prior=True),  ei_constrained),
        "surrogate_noprior": (LHSFilteredDesign(), GPResidual(use_prior=False), ei_constrained),
        "surrogate_lhs_only": (LHSDesign(),       GPResidual(use_prior=True),  ei_constrained),
        "surrogate_rbf":     (LHSFilteredDesign(), RBFResidual(use_prior=True),  ei_constrained),
        "rbf_noprior":       (LHSFilteredDesign(), RBFResidual(use_prior=False), ei_constrained),
        "surrogate_poly":    (LHSFilteredDesign(), PolySurrogate(),             ei_constrained),
        "prior_only":        (LHSFilteredDesign(), PriorOnly(),                 ei_constrained),
    }
    if name not in table:
        raise ValueError(f"未知方法 {name}；可选 {list(table)} + {list(BASELINES)}")
    design, surrogate, acq = table[name]
    return prob, design, surrogate, acq


def run_one(name, prob_cfg, opt_cfg, logger=print):
    """跑单个方法 + 单个种子。返回 (OptResult, prob)。"""
    target = make_method(name, prob_cfg, opt_cfg)
    if target is None:                   # 基线
        prob = make_problem(**vars(prob_cfg))
        if name == "smf":                # SMF 需要谱先验作代理均值
            return BASELINES[name](opt_cfg, prob_cfg, prob.evaluator, prob.prior_fn,
                                   logger=logger), prob
        return BASELINES[name](opt_cfg, prob_cfg, prob.evaluator, logger=logger), prob
    prob, design, surrogate, acq = target
    res = opt(opt_cfg, prob_cfg, prob.evaluator, prob.prior_fn,
              design=design, surrogate=surrogate, acq_fn=acq, logger=logger)
    return res, prob


def run_sweep(name, prob_cfg, opt_cfg, seeds, logger=print):
    """同方法多种子。"""
    runs = []
    for s in seeds:
        cfg = OptConfig(**{**vars(opt_cfg), "seed": s})
        logger(f"[{name}] seed={s}")
        res, prob = run_one(name, prob_cfg, cfg, logger=logger)
        logger(f"  -> {res.summary()}")
        runs.append(res)
    return runs


def save_runs(paths, tag, runs, prob_cfg, opt_cfg):
    bs = np.array([r.best_so_far for r in runs])
    bx = np.array([r.best_x for r in runs])
    bf = np.array([r.best_f for r in runs])
    p = save_npz(paths, tag, best_so_far=bs, best_x=bx, best_f=bf,
                 cfg=np.array([prob_cfg.a, prob_cfg.lamhat0, prob_cfg.gamma,
                               prob_cfg.N, prob_cfg.T, prob_cfg.M,
                               opt_cfg.B, opt_cfg.n_init, opt_cfg.n_pool]))
    save_json(paths, tag + "-meta",
              dict(method=tag, a=prob_cfg.a, lamhat0=prob_cfg.lamhat0, gamma=prob_cfg.gamma,
                   N=prob_cfg.N, T=prob_cfg.T, M=prob_cfg.M, B=opt_cfg.B,
                   n_init=opt_cfg.n_init, n_pool=opt_cfg.n_pool,
                   median_final=float(np.median(bf)), best=float(bf.min()), worst=float(bf.max())))
    return p
