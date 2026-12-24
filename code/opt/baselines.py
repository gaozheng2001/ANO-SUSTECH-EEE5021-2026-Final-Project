"""无模型基线：LHS / 随机 / 差分进化（统一按"真仿真次数"计预算）。"""
import numpy as np
from scipy.stats import qmc
from opt.framework import OptResult


def _wrap(X, F, wall):
    k = int(np.argmin(F))
    return OptResult(best_x=X[k], best_f=float(F[k]), X=X, F=F,
                     best_so_far=np.minimum.accumulate(F), n_eval=len(F), wall=wall)


def run_lhs(cfg, prob, evaluator, logger=print):
    import time
    t0 = time.perf_counter()
    s = qmc.LatinHypercube(d=3, scramble=True, seed=cfg.seed)
    X = qmc.scale(s.random(cfg.B), prob.lb, prob.ub)
    F = evaluator(X)
    return _wrap(X, F, time.perf_counter() - t0)


def run_random(cfg, prob, evaluator, logger=print):
    import time
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    X = prob.lb + (prob.ub - prob.lb) * rng.random((cfg.B, 3))
    F = evaluator(X)
    return _wrap(X, F, time.perf_counter() - t0)


def run_de(cfg, prob, evaluator, logger=print):
    """差分进化；按真仿真次数截断预算。"""
    import time
    from scipy.optimize import differential_evolution
    t0 = time.perf_counter()
    hist_X, hist_F = [], []
    budget = {"n": 0}

    class _Stop(Exception):
        pass

    def obj(x):
        if budget["n"] >= cfg.B:
            raise _Stop
        v = float(evaluator(x[None, :])[0])
        budget["n"] += 1
        hist_X.append(np.array(x, float))
        hist_F.append(v)
        return v if np.isfinite(v) else 1e6

    try:
        differential_evolution(obj, list(zip(prob.lb, prob.ub)),
                               popsize=max(6, cfg.B // 8), maxiter=10000, tol=0,
                               seed=cfg.seed, polish=False, init="latinhypercube")
    except _Stop:
        pass
    X = np.array(hist_X); F = np.array(hist_F)
    return _wrap(X, F, time.perf_counter() - t0)




def run_pso(cfg, prob, evaluator, logger=print):
    """标准粒子群（全局版），按真仿真次数截断预算。"""
    import time
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    lb, ub = np.asarray(prob.lb, float), np.asarray(prob.ub, float)
    n_p = max(8, cfg.B // 5)
    X = lb + (ub - lb) * rng.random((n_p, 3))
    V = (rng.random((n_p, 3)) - 0.5) * (ub - lb) * 0.1
    pbest, pbest_f = X.copy(), np.full(n_p, np.inf)
    gbest, gbest_f = None, np.inf
    hist_X, hist_F, used = [], [], 0
    w, c1, c2 = 0.72, 1.49, 1.49

    def ev(x):
        nonlocal used, gbest, gbest_f
        v = float(evaluator(x[None, :])[0])
        used += 1
        hist_X.append(np.array(x, float)); hist_F.append(v)
        return v

    for i in range(n_p):
        if used >= cfg.B:
            break
        f = ev(X[i])
        pbest_f[i] = f
        if f < gbest_f:
            gbest, gbest_f = X[i].copy(), f
    while used < cfg.B and gbest is not None:
        r1, r2 = rng.random((n_p, 3)), rng.random((n_p, 3))
        V = w * V + c1 * r1 * (pbest - X) + c2 * r2 * (gbest - X)
        V = np.clip(V, -0.2 * (ub - lb), 0.2 * (ub - lb))
        X = np.clip(X + V, lb, ub)
        for i in range(n_p):
            if used >= cfg.B:
                break
            f = ev(X[i])
            if f < pbest_f[i]:
                pbest[i], pbest_f[i] = X[i].copy(), f
                if f < gbest_f:
                    gbest, gbest_f = X[i].copy(), f
    return _wrap(np.array(hist_X), np.array(hist_F), time.perf_counter() - t0)


def run_smf(cfg, prob, evaluator, prior_fn, logger=print):
    """SMF（Lecture 12）：代理模型 + 模式搜索。

    每轮：用已评估点拟合 GP（谱作均值）→ 在**代理**上做模式搜索（不花真仿真）
    → 取代理最优点做 1 次真仿真。与我们的方法只差"用 EI 还是模式搜索选点"。
    """
    import time
    from opt.strategies import GPResidual, LHSFilteredDesign
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)
    design = LHSFilteredDesign()
    X_pool = design.pool(cfg, prob, rng)
    prior_pool = np.asarray(prior_fn(X_pool), float)
    idx = design.select(cfg, prob, X_pool, prior_pool, rng)
    X = np.zeros((cfg.B, 3)); F = np.full(cfg.B, np.inf)
    n0 = min(cfg.n_init, cfg.B)
    X[:n0] = X_pool[idx][:n0]
    F[:n0] = evaluator(X[:n0])
    prior_hist = np.asarray(prior_fn(X[:n0]), float)
    it = n0
    step = 0.15 * (np.asarray(prob.ub) - np.asarray(prob.lb))
    while it < cfg.B:
        ok = np.isfinite(F[:it])
        if ok.sum() < 4:
            cand = [j for j in np.argsort(prior_pool) if j not in set(idx.tolist())]
            x_new = X_pool[cand[0]] if cand else X_pool[int(np.argmin(np.abs(prior_pool)))]
        else:
            y = np.log(np.maximum(F[:it][ok], 1e-12))
            gp = GPResidual(use_prior=True).fit(X[:it][ok], y, prior_hist[ok])
            x_new = X[:it][ok][int(np.argmin(y))].copy()
            # 在代理上做模式搜索（坐标方向、步长减半）
            steps = step.copy()
            cur = x_new.copy()
            for _ in range(8):
                improved = False
                for d in range(3):
                    for sgn in (+1, -1):
                        cand = cur.copy()
                        cand[d] = np.clip(cand[d] + sgn * steps[d], prob.lb[d], prob.ub[d])
                        pc = np.asarray(prior_fn(cand[None, :]), float)
                        mu, _ = gp.predict(cand[None, :], pc)
                        cur_mu, _ = gp.predict(cur[None, :], np.asarray(prior_fn(cur[None, :]), float))
                        if float(mu[0]) < float(cur_mu[0]):
                            cur, improved = cand, True
                if not improved:
                    steps *= 0.5
            x_new = cur
        X[it] = x_new
        F[it] = evaluator(x_new[None, :])[0]
        prior_hist = np.append(prior_hist, float(np.asarray(prior_fn(x_new[None, :]))[0]))
        it += 1
    return _wrap(X[:it], F[:it], time.perf_counter() - t0)


BASELINES = {"lhs": run_lhs, "random": run_random, "de": run_de,
             "pso": run_pso, "smf": run_smf}
