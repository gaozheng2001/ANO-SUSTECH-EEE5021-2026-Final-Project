"""核心优化框架 opt()：候选池 → 粗模型 → 精筛 → 迭代。

设计：所有"方法"都以策略对象注入（design / surrogate / acq_fn），
框架本身只管预算计数、可行分类、历史记录。对比不同方法时无需改这里。
"""
from dataclasses import dataclass, field
import time
import numpy as np
from sklearn.linear_model import LogisticRegression

from opt.strategies import (ei_constrained, propose_local, featurize,
                        pi_constrained, exploit_acq, ucb_acq)


@dataclass
class OptResult:
    best_x: np.ndarray
    best_f: float
    X: np.ndarray                 # 全部被真仿真过的点
    F: np.ndarray                 # 对应的 t90（Inf = 右删失/发散）
    best_so_far: np.ndarray       # 每次评估后的最好值
    n_eval: int
    wall: float
    trace: list = field(default_factory=list)   # 每次迭代的记录（来源/代理预测/EI）

    def summary(self):
        b, k, ph = self.best_x
        return (f"best t90={self.best_f:.4f}  at b={b:.3f} k={k:.3f} phi={ph:.3f}  "
                f"({self.n_eval} sims, {self.wall:.0f}s)")


def opt(cfg, prob, evaluator, prior_fn, design, surrogate, acq_fn=ei_constrained,
        logger=print):
    """核心框架。

    cfg    : OptConfig（预算/种子/池大小）
    prob   : ProblemConfig（物理参数，供 prior_fn 使用）
    evaluator(X) -> t90 数组（Inf = 不可行）
    prior_fn(X)  -> 物理粗模型预测（log 尺度；NaN = 粗模型无信息）
    design     : 策略对象，需实现 .pool(cfg, prob, rng) 与 .select(cfg, prob, X_pool, prior_pool, rng)
    surrogate  : 策略对象，需实现 .fit(X, y, prior_vals) 与 .predict(Xq, prior_vals)
    acq_fn     : 采集函数 (mu, sd, fbest, pvalid) -> acq
    """
    t_start = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    _acq = getattr(cfg, "acq", "ei")
    if _acq in ("pi", "exploit", "ucb"):     # 消融：换采集函数（默认 ei）
        acq_fn = {"pi": pi_constrained, "exploit": exploit_acq, "ucb": ucb_acq}[_acq]

    # ① 候选池
    X_pool = design.pool(cfg, prob, rng)
    # ② 粗模型（谱，10 ms/点）
    prior_pool = np.asarray(prior_fn(X_pool), dtype=float)
    filled = prior_pool.copy()
    finite = np.isfinite(prior_pool)
    filled[~finite] = np.nanmean(prior_pool) if finite.any() else 0.0

    # ③ 精筛：按策略挑 n_init 点，做真仿真
    init_idx = design.select(cfg, prob, X_pool, prior_pool, rng)
    X = np.full((cfg.B, 3), np.nan)
    F = np.full(cfg.B, np.inf)
    X[:cfg.n_init] = X_pool[init_idx]
    F[:cfg.n_init] = evaluator(X[:cfg.n_init])
    # prior_hist[0] 为占位（与 F/X 的 1-based 切片对齐）；初始点直接取池内的精确值
    prior_hist = np.full(cfg.B + 1, np.nan)
    prior_hist[1:cfg.n_init + 1] = prior_pool[init_idx]
    tried = set(int(i) for i in init_idx)        # 已评估过的池索引（fallback 去重要用）
    trace = [dict(stage="init", n=cfg.n_init,
                  best=float(np.nanmin(F[:cfg.n_init])))]
    logger(f"  [init] {cfg.n_init} 点 → best={np.nanmin(F[:cfg.n_init]):.4f}")

    # ④ 迭代
    for it in range(cfg.n_init, cfg.B):
        ok = np.isfinite(F[:it])
        if ok.sum() < 4:                       # 可行点太少：退回粗模型排序
            # 只从"没评估过"的池点里按先验取最好；否则会连续多轮评估同一个点
            cand = [j for j in np.argsort(filled) if j not in tried]
            j = cand[0] if cand else int(np.argmax(filled))
            x_new = X_pool[j]
            tried.add(j)
            trace.append(dict(stage="fallback_prior", it=it))
        else:
            y = np.log(np.maximum(F[:it][ok], 1e-12))
            # 训练集的物理均值：迭代点已单独算好（prior_hist），不再用"最近池点"近似
            prior_train = prior_hist[1:it + 1][ok]
            surrogate.fit(X[:it][ok], y, prior_train)
            # 可行概率（logistic）
            if getattr(cfg, "constrained_ei", True) and (~ok).any():
                # 分类器与 GP 用同一套特征（φ → cos/sin），否则可行性边界在 φ 上不连续
                F_it, F_pool = featurize(X[:it]), featurize(X_pool)
                mu_x, sd_x = F_it.mean(0), F_it.std(0) + 1e-12
                lr = LogisticRegression(max_iter=500).fit((F_it - mu_x) / sd_x, ok.astype(int))
                pvalid = lr.predict_proba((F_pool - mu_x) / sd_x)[:, 1]

                def pvalid_fn(Z, _lr=lr, _m=mu_x, _s=sd_x):
                    return _lr.predict_proba((featurize(Z) - _m) / _s)[:, 1]
            else:
                pvalid, pvalid_fn = None, None
            fbest = y.min()
            x_new, acq_info = propose_local(surrogate, acq_fn, X_pool, filled, fbest, pvalid,
                                            X[:it], prob.lb, prob.ub, cfg.n_local_starts,
                                            prior_fn=prior_fn, pvalid_fn=pvalid_fn,
                                            dedup=getattr(cfg, "dedup_starts", True),
                                            continuous=(getattr(cfg, "local_opt", "lbfgsb") != "grid"),
                                            polish=getattr(cfg, "polish", False))
            trace.append(dict(stage="acq", it=it, fbest=float(fbest),
                              acq_max=acq_info["acq_max"], n_starts=acq_info["n_starts"],
                              from_pool=acq_info["from_pool"], pvalid=acq_info["pvalid"]))
        X[it] = x_new
        F[it] = evaluator(x_new[None, :])[0]
        prior_hist[it + 1] = float(np.asarray(prior_fn(x_new[None, :])).ravel()[0])
        if cfg.verbose:
            v = F[it]
            logger(f"  [{it+1:3d}] b={x_new[0]:6.3f} k={x_new[1]:5.3f} phi={x_new[2]:5.3f}"
                   f"  t90={'inf' if not np.isfinite(v) else f'{v:.4f}'}"
                   f"   best={np.nanmin(F[:it+1]):.4f}")

    bsf = np.minimum.accumulate(F)
    kbest = int(np.argmin(F))
    return OptResult(best_x=X[kbest], best_f=float(F[kbest]), X=X, F=F,
                     best_so_far=bsf, n_eval=cfg.B,
                     wall=time.perf_counter() - t_start, trace=trace)

