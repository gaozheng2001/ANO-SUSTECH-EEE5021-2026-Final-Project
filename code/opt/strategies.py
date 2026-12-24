"""可替换的策略：初始设计 / 代理模型 / 采集函数。

对比不同方法时只换这里的实现，framework.opt() 不动。
"""
import numpy as np
from scipy.stats import qmc, norm
from scipy.optimize import minimize
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel as C, WhiteKernel


# ================================================================ 初始设计
# ---------------------------------------------------------------- 特征工程（模块级开关）
# φ 是否用 (cos, sin) 编码。set_phi_circular(False) 可做"欧氏 φ"的消融对照。
_PHI_CIRCULAR = True


def set_phi_circular(flag):
    global _PHI_CIRCULAR
    _PHI_CIRCULAR = bool(flag)


def phi_circular():
    return _PHI_CIRCULAR


def featurize(X):
    """(b,k,phi) → (b,k,cos phi,sin phi)（当 phi_circular=True）。

    φ 是周期变量：欧氏距离会把 φ=0 与 φ=2π（物理等价）判成"最远"，
    导致 GP 在 φ 边界不连续、无法互借信息。换成单位圆坐标后距离有界且连续。
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    if not _PHI_CIRCULAR:
        return X
    return np.column_stack([X[:, 0], X[:, 1], np.cos(X[:, 2]), np.sin(X[:, 2])])


class LHSDesign:
    """纯 LHS：不使用粗模型。"""
    name = "lhs"

    def pool(self, cfg, prob, rng):
        s = qmc.LatinHypercube(d=3, scramble=True, seed=cfg.seed)
        return qmc.scale(s.random(cfg.n_pool), prob.lb, prob.ub)

    def select(self, cfg, prob, X_pool, prior_pool, rng):
        return rng.choice(len(X_pool), cfg.n_init, replace=False)


class LHSFilteredDesign(LHSDesign):
    """本项目方法：候选池 → 用粗模型排序取前一半，另一半 maximin 分散（防先验系统性偏差）。"""
    name = "lhs_spectrum_filtered"

    def select(self, cfg, prob, X_pool, prior_pool, rng):
        finite = np.isfinite(prior_pool)
        if not finite.any():
            return super().select(cfg, prob, X_pool, prior_pool, rng)
        filled = prior_pool.copy()
        filled[~finite] = np.nanmean(prior_pool)
        n_prior = int(np.ceil(cfg.n_init / 2))
        picked = []
        for j in np.argsort(filled):
            if not picked or np.min(np.linalg.norm(X_pool[picked] - X_pool[j], axis=1)) > 1.0:
                picked.append(int(j))
                if len(picked) >= n_prior:
                    break
        rest = [j for j in range(len(X_pool)) if j not in set(picked)]
        if len(picked) < cfg.n_init and rest:
            dmin = [np.min(np.linalg.norm(X_pool[picked] - X_pool[j], axis=1)) for j in rest]
            picked += [rest[i] for i in np.argsort(-np.array(dmin))][: cfg.n_init - len(picked)]
        return np.array(picked[: cfg.n_init], int)


class PriorTopDesign(LHSDesign):
    """消融用：初始点直接取候选池里谱预测最好的 n_init 个（不做 maximin 分散）。"""
    name = "lhs_prior_top"

    def select(self, cfg, prob, X_pool, prior_pool, rng):
        filled = np.where(np.isfinite(prior_pool), prior_pool, np.inf)
        return np.argsort(filled)[: cfg.n_init]


def pattern_polish(surrogate, prior_fn, x0, lb, ub, rounds=8, frac=0.15):
    """在**代理**上做模式搜索（坐标方向 + 步长减半），最小化预测 log t90。

    这是 SMF 的核心动作：不花真仿真，只利用代理的局部信息把点"推"到代理最优附近。
    """
    lb, ub = np.asarray(lb, float), np.asarray(ub, float)
    step = frac * (ub - lb)
    cur = np.clip(np.asarray(x0, float), lb, ub)

    def mu(z):
        z2 = np.atleast_2d(z)
        pv = np.asarray(prior_fn(z2), dtype=float) if prior_fn is not None else np.zeros(1)
        return float(surrogate.predict(z2, pv)[0][0])

    f_cur = mu(cur)
    for _ in range(rounds):
        improved = False
        for d in range(len(cur)):
            for sgn in (+1.0, -1.0):
                cand = cur.copy()
                cand[d] = np.clip(cand[d] + sgn * step[d], lb[d], ub[d])
                fc = mu(cand)
                if fc < f_cur - 1e-12:
                    cur, f_cur, improved = cand, fc, True
        if not improved:
            step = step * 0.5
    return cur


# ================================================================ 代理模型
class GPResidual:
    """GP 建在"残差"上：训练 y − m(x)，预测 GP(x) + m(x)。

    m(x) 是物理粗模型（谱给出的 log(ln10/|μ|)）；use_prior=False 时 m≡0（消融）。
    """
    def __init__(self, use_prior=True, alpha=1e-10):
        self.use_prior, self.alpha = use_prior, alpha
        self.name = "gp_spectrum_mean" if use_prior else "gp_plain"

    def fit(self, X, y, prior_vals):
        m = prior_vals if self.use_prior else np.zeros(len(y))
        m = np.where(np.isfinite(m), m, 0.0)
        Xf = featurize(X)                       # φ 用 (cos, sin) 编码（4 维）
        kern = (C(1.0, (1e-3, 1e3))
                * RBF(np.full(Xf.shape[1], 0.3), (1e-2, 1e2)))   # 噪声由 alpha 处理，不再叠 WhiteKernel
        gp = GaussianProcessRegressor(kernel=kern, alpha=self.alpha, normalize_y=False,
                                      n_restarts_optimizer=2, random_state=0)
        self.sc = (Xf.mean(0), Xf.std(0) + 1e-12)
        gp.fit((Xf - self.sc[0]) / self.sc[1], y - m)
        self.gp = gp
        return self

    def predict(self, Xq, prior_vals):
        mu, sd = self.gp.predict((featurize(Xq) - self.sc[0]) / self.sc[1], return_std=True)
        if self.use_prior:
            pv = np.where(np.isfinite(prior_vals), prior_vals, 0.0)
            mu = mu + pv
        return mu, np.maximum(sd, 1e-9)


class RBFResidual:
    """RBF 插值代理（thin-plate spline），与 GPResidual 同接口。

    use_prior=True 时同样拟合"残差" y − m(x)；RBF 不给预测方差，sd 取常数，
    于是 EI 退化为纯 exploitation（只看均值）。
    """
    def __init__(self, use_prior=True, smoothing=1e-8):
        self.use_prior, self.smoothing = use_prior, smoothing
        self.name = "rbf_spectrum_mean" if use_prior else "rbf_plain"

    def fit(self, X, y, prior_vals):
        from scipy.interpolate import RBFInterpolator
        m = (np.where(np.isfinite(prior_vals), prior_vals, 0.0)
             if self.use_prior else np.zeros(len(y)))
        Xf = featurize(X)
        self.sc = (Xf.mean(0), Xf.std(0) + 1e-12)
        Xs = (Xf - self.sc[0]) / self.sc[1]
        try:
            self.rbf = RBFInterpolator(Xs, y - m, kernel="thin_plate_spline",
                                       smoothing=self.smoothing)
        except Exception:
            self.rbf = None
            self.fallback = float(np.mean(y - m))
        return self

    def predict(self, Xq, prior_vals):
        Xs = (featurize(Xq) - self.sc[0]) / self.sc[1]
        mu = self.rbf(Xs) if self.rbf is not None else np.full(len(Xq), self.fallback)
        if self.use_prior:
            mu = mu + np.where(np.isfinite(prior_vals), prior_vals, 0.0)
        return mu, np.full(len(Xq), 1e-3)


class PolySurrogate:
    """二次多项式（含交叉项）最小二乘，拟合 log t90。"""
    name = "poly2"

    def _feat(self, X):
        F = featurize(X)
        cols = [np.ones(len(F)), F]
        for i in range(F.shape[1]):
            for j in range(i, F.shape[1]):
                cols.append((F[:, i] * F[:, j])[:, None])
        return np.column_stack(cols)

    def fit(self, X, y, prior_vals):
        self.sc = (X.mean(0), X.std(0) + 1e-12)
        A = self._feat(X)
        self.coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return self

    def predict(self, Xq, prior_vals):
        A = self._feat(Xq)
        return A @ self.coef, np.full(len(Xq), 1e-3)


class PriorOnly:
    """零拟合：直接拿粗模型（谱）当预测值（sd 取常数）。

    用来分离"物理先验本身"与"GP 残差拟合"各自的贡献。
    """
    name = "prior_only"

    def fit(self, X, y, prior_vals):
        return self

    def predict(self, Xq, prior_vals):
        pv = np.where(np.isfinite(prior_vals), prior_vals, 0.0)
        return pv, np.full(len(Xq), 1e-3)


def pi_constrained(mu, sd, fbest, pvalid=None):
    """PI（概率改进）：Φ((fbest−μ)/σ)，再乘可行概率。探索比 EI 弱。"""
    z = (fbest - mu) / np.maximum(sd, 1e-12)
    pi = norm.cdf(z)
    return pi if pvalid is None else pi * pvalid


def exploit_acq(mu, sd, fbest, pvalid=None):
    """纯利用：偏好预测最好的点（完全不看 σ）。"""
    acq = -mu
    return acq if pvalid is None else acq * pvalid


def ucb_acq(mu, sd, fbest, pvalid=None, kappa=1.0):
    """UCB（最小化版）：−(μ − κσ)，探索强度由 κ 控制。"""
    acq = -(mu - kappa * sd)
    return acq if pvalid is None else acq * pvalid


# ================================================================ 采集函数
def ei_constrained(mu, sd, fbest, pvalid=None):
    """EI = (fbest−μ)Φ(z) + σφ(z)；再乘可行概率（约束 EI）。"""
    z = (fbest - mu) / sd
    ei = (fbest - mu) * norm.cdf(z) + sd * norm.pdf(z)
    return ei if pvalid is None else ei * pvalid


def propose_local(surrogate, acq_fn, X_pool, prior_pool, fbest, pvalid_pool,
                  X_hist, lb, ub, n_starts=5, prior_fn=None, pvalid_fn=None, dedup=True,
                  continuous=True, polish=False):
    """池上算**约束** EI → 取前 k 个作起点 → 对**真实**采集函数做 L-BFGS-B 连续优化。

    关键：`prior_fn` 必须传入并在优化过程中对候选点实时求值。
    否则先验 m(x) 会被冻结成起点的常数 `_p`，EI 的梯度里丢掉 ∇m，
    连续优化退化成"按先验排序"（实测会让 surrogate_prior / prior_only / RBF
    收敛到同一个点）。`pvalid_fn` 同理：池上算的是约束 EI，连续优化也必须带约束。
    """
    mu, sd = surrogate.predict(X_pool, prior_pool)
    acq = acq_fn(mu, sd, fbest, pvalid_pool)
    for x in X_hist:
        acq[np.linalg.norm(X_pool - x, axis=1) < 1e-9] = -np.inf
    # 起点按"归一化空间距离"贪心去重：EI 多峰时 n_starts 个起点可能全挤在同一个峰
    span = np.maximum(np.asarray(ub, float) - np.asarray(lb, float), 1e-12)
    picked = []
    if dedup:
        for j in np.argsort(-acq):
            if not np.isfinite(acq[j]):
                continue
            xj = (X_pool[j] - lb) / span
            if all(np.linalg.norm(xj - (X_pool[p] - lb) / span) > 0.15 for p in picked):
                picked.append(int(j))
            if len(picked) >= n_starts:
                break
    else:
        picked = [int(j) for j in np.argsort(-acq)[:n_starts] if np.isfinite(acq[j])]

    if not continuous:
        j = int(np.argmax(acq))
        x_pool = np.clip(X_pool[j], lb, ub)
        if polish:
            x_pool = pattern_polish(surrogate, prior_fn, x_pool, lb, ub)
        return x_pool, dict(acq_max=float(acq[j]), n_starts=0, from_pool=True, pvalid=None)

    best_x, best_val = None, np.inf
    for j in picked:
        p_seed = prior_pool[j] if np.isfinite(prior_pool[j]) else 0.0

        def neg(z, _p=p_seed):
            z2 = np.atleast_2d(z)
            pv = np.asarray(prior_fn(z2), dtype=float) if prior_fn is not None \
                else np.array([_p])
            m, s = surrogate.predict(z2, pv)
            pvp = pvalid_fn(z2) if pvalid_fn is not None else None
            return -float(acq_fn(m, s, fbest, pvp)[0])

        try:
            r = minimize(neg, X_pool[j], bounds=list(zip(lb, ub)),
                         method="L-BFGS-B", options=dict(maxiter=60))
            cand, val = r.x, r.fun
        except Exception:
            cand, val = X_pool[j], -acq[j]
        if val < best_val:
            best_val, best_x = val, cand
    # 连续优化的结果必须"打得过"池上的最优，否则退回池点（防优化把 EI 弄小）
    j_best = int(np.argmax(acq))
    if best_x is None or not np.isfinite(best_val) or best_val > -acq[j_best] + 1e-12:
        x, from_pool = X_pool[j_best], True
    else:
        x, from_pool = best_x, False
    if len(X_hist) and np.min(np.linalg.norm(X_hist - x, axis=1)) < 1e-6:
        x, from_pool = X_pool[j_best], True
    x = np.clip(x, lb, ub)
    if polish:
        x = pattern_polish(surrogate, prior_fn, x, lb, ub)
    info = dict(acq_max=float(acq[j_best]), n_starts=len(picked), from_pool=bool(from_pool),
                pvalid=float(pvalid_fn(np.atleast_2d(x))[0]) if pvalid_fn is not None else None)
    return x, info
