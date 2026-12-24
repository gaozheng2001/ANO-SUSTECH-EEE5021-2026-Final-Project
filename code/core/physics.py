"""物理与数值：λ 剖面、反步增益核、冻结谱、闭环仿真、评估与问题实例化。

本模块把原来分散在 kernel/spec/sim/profile/problem 五个文件里的内容合成一处——
这些都属于"本问题的物理与数值实现"，不属于优化框架，细分只会增加跳转成本。

层次（自下而上）
  1. lam_profile / make_lam            空间变反应速率 λ(x)（含零均值重偏置）
  2. controller_kernel_solver_box      box 二阶核求解（numba）
  3. kernel_ops / boundary_coeff       由核矩阵抽出闭环算子与边界系数
  4. sim_closedloop                    闭环仿真（CN + Sherman–Morrison + 自适应）
  5. spectrum_mu / kernel_coeff        冻结自适应的谱（物理粗模型）
  6. sim_t90 / ReactorProblem          单点评估封装与问题实例化（供框架调用）
"""
import numpy as np
import scipy.linalg as sla
from numba import njit


# ============================================================ 1. λ(x)




"""空间变反应速率剖面 λ(x)（含零均值重偏置）与真仿真评估封装。"""

A_DEFAULT = 20.0


def lam_profile(a, b, k, ph, x):
    """λ(x) = a + b[sin(2πkx+φ) − I(k,φ)]，I = (cosφ − cos(2πk+φ))/(2πk)。

    重偏置保证 ∫λ dx = a 对非整数 k 也成立（整数 k 时 I=0，退化为原式）。
    """
    x = np.asarray(x, dtype=float)
    k = float(k)
    if k <= 0:
        raise ValueError("k 必须为正")
    I = (np.cos(ph) - np.cos(2*np.pi*k + ph)) / (2*np.pi*k) if k > 0 else 0.0
    return (a - b*I) + b*np.sin(2*np.pi*k*x + ph)


def make_lam(a, b, k, ph):
    return lambda x: lam_profile(a, b, k, ph, x)


def sim_t90(b, k, ph, a=A_DEFAULT, N=100, T=2.0, M=2000, gamma=1.0,
            lamhat0=None, Lproj=50.0, scheme="cn", t90_frac=0.1):
    """一次真仿真：返回 (t90, info)。未在 T 内收敛或发散 → t90 = Inf。"""
    lh0 = a if lamhat0 is None else lamhat0
    dt = T / M
    r = sim_closedloop(make_lam(a, b, k, ph), N=N, T=T, dt=dt, gamma=gamma,
                       lamhat0=lh0, Lproj=Lproj, scheme=scheme, t90_frac=t90_frac)
    t90 = r["t90"]
    if r["diverged"] or (t90 is None) or not np.isfinite(t90):
        t90 = np.inf
    info = dict(Umax=r["Umax"], lamdiff=r["lamdiff"], diverged=bool(r["diverged"]),
                nt=r["nt"], dt=r["dt"])
    return float(t90), info


# ============================================================ 2-3. box 核与闭环算子


"""反步增益核求解（box 二阶格式，numba 实现，仅依赖 numpy/numba）。

核 PDE:   k_xx - k_yy = B(y) k ,  0 <= y <= x <= 1
边界:     k(x,0) = 0 ,  k(x,x) = -1/2 ∫_0^x B
特征坐标 xi = x+y, eta = x-y 下的 box 二阶格式（c = h^2/16，同一反对角线独立推进）。

与 MATLAB 版 `kernel_box.m`（同一格式）交叉验证过，逐点差 3.7e-13。
"""


@njit(cache=True, fastmath=True)
def _char_diag_and_lambda(B_values, N, L):
    """对角线数据 k(x,x) = -1/2∫_0^x B，以及 B 在半格点 y = m h / 2 上的值。"""
    h = L / N
    integ = np.zeros(N + 1)
    for k in range(1, N + 1):
        integ[k] = integ[k - 1] + 0.5 * (B_values[k - 1] + B_values[k]) * h
    lam_h = np.empty(2 * N + 1)
    diag = np.empty(2 * N + 1)
    for m in range(2 * N + 1):
        i0 = m // 2
        if i0 >= N:
            diag[m] = integ[N]
            lam_h[m] = B_values[N]
        elif m % 2 == 0:
            diag[m] = integ[i0]
            lam_h[m] = B_values[i0]
        else:
            diag[m] = 0.5 * (integ[i0] + integ[i0 + 1])
            lam_h[m] = 0.5 * (B_values[i0] + B_values[i0 + 1])
    return diag, lam_h


@njit(cache=True, fastmath=True)
def controller_kernel_solver_box(B_values, N, L=1.0):
    """返回 (N+1)x(N+1) 的下三角核 k(x_i, y_j)（k[i,j] = k(i h, j h)）。"""
    h = L / N
    diag, lam_h = _char_diag_and_lambda(B_values, N, L)
    c = h * h / 16.0
    K = np.zeros((2 * N + 1, N + 1))
    for m in range(2 * N + 1):
        K[m, 0] = -0.5 * diag[m]
    for j in range(1, N + 1):
        K[j, j] = 0.0
        for i in range(j + 1, 2 * N - j + 1):
            m = i - j
            rhs = (K[i, j - 1] + K[i - 1, j] - K[i - 1, j - 1]
                   + c * (lam_h[m] * K[i - 1, j - 1]
                          + lam_h[m + 1] * K[i, j - 1]
                          + lam_h[m - 1] * K[i - 1, j]))
            K[i, j] = rhs / (1.0 - c * lam_h[m])
    out = np.zeros((N + 1, N + 1))
    for i in range(N + 1):
        for j in range(i + 1):
            out[i, j] = K[i + j, i - j]
    return out


# ============================================================ 4. 闭环仿真


"""闭环仿真（状态反馈 + Lyapunov 型参数自适应），Crank-Nicolson 时间推进。

被控对象:  u_t = u_xx + lam(x) u,  u(0,t)=0, u(1,t)=U(t)
控制律:    U = ∫_0^1 k(1,y) u(y) dy ，核由 **标称/估计** lamhat 解出
自适应:    lamhat_t = Proj( gamma * u/(1+||w||^2) * (w - ∫_x^1 k(y,x) w dy) )
边界:      u(1)=U 隐式化（Sherman-Morrison 秩一修正），保证大 N 稳定

与 MATLAB 版 sim_closedloop.m 同格式；核求解用 kernel.py（numba box）。
"""


def kernel_ops(G, N, h):
    """从物理坐标核矩阵抽出 Wmat / Tmat / k1（与 MATLAB kernel_ops 同约定）。"""
    J, L = np.meshgrid(np.arange(N + 1), np.arange(N + 1), indexing='ij')
    maskQ = (J >= L).astype(float)
    maskT = (L >= J).astype(float)
    wcoef = np.ones((N + 1, N + 1)); wcoef[(L == 0) | (L == J)] = 0.5
    twcoef = np.ones((N + 1, N + 1)); twcoef[(L == N) | (L == J)] = 0.5
    Wmat = h * G * maskQ * wcoef
    Tmat = h * G * maskT * twcoef
    k1 = G[N, :].copy()
    return k1, Wmat, Tmat


def boundary_coeff(k1, wq, N):
    return (wq[1:N] * k1[1:N]) / (1.0 - wq[N] * k1[N])


def sim_closedloop(lam, N=100, T=2.0, dt=1e-3, gamma=0.0, lamhat0=None,
                   Lproj=np.inf, u0=None, updateEvery=1, recordEvery=0,
                   scheme="cn", t90_frac=0.1, t90_hold=0):
    """返回 dict：t90 / Umax / nu / t / diverged / lamdiff / nt / dt。"""
    h = 1.0 / N
    xj = np.linspace(0.0, 1.0, N + 1)
    lamv = _to_profile(lam, xj, N)
    # --- 初值
    if u0 is None:
        u = np.sin(np.pi * xj)
    else:
        u = np.asarray(u0(xj) if callable(u0) else u0, dtype=float).ravel().copy()
    # --- 自适应设置
    adaptive = gamma != 0.0
    if lamhat0 is None:
        lamhat = lamv.copy()
    else:
        lamhat = _to_profile(lamhat0, xj, N)
    lamhat = np.clip(lamhat, -Lproj, Lproj)
    # --- 初值与边界兼容（u(1)=U(0)）
    wq = trapz_weights(N)
    G0 = controller_kernel_solver_box(lamhat, N)
    k1_0, _, _ = kernel_ops(G0, N, h)
    cvec0 = boundary_coeff(k1_0, wq, N)
    U0 = float(wq @ (k1_0 * u))              # 控制律：U = Σ_l wq_l k1_l u_l
    Ux = float(wq @ (k1_0 * xj))             # 与 MATLAB compatU 同公式
    c  = U0 / (1.0 - Ux)
    u  = u + c * xj
    u[0] = 0.0
    U0 = float(wq @ (k1_0 * u))              # 兼容化之后的 U(0)
    # --- 显式时按 CFL 取 dt
    if scheme == "explicit":
        dt = min(dt, 0.4 * h**2 / max(lamv.max(), 1e-12))
    nt = int(round(T / dt))
    # --- CN 预分解（矩阵只依赖真值 lam）
    a = dt / 2.0
    m = N - 1
    bd = 1 + a * (2 / h**2 - lamv[1:N])
    bu = -a / h**2 * np.ones(m - 1)
    bl = -a / h**2 * np.ones(m - 1)
    den = np.zeros(m); cp = np.zeros(m)
    den[0] = bd[0]
    if m > 1:
        cp[0] = bu[0] / den[0]
    for i in range(1, m):
        den[i] = bd[i] - bl[i - 1] * cp[i - 1] if i > 0 else bd[i]
        if i < m - 1:
            cp[i] = bu[i] / den[i]
    ed = 1 - a * (2 / h**2 - lamv[1:N])
    eu = a / h**2 * np.ones(m - 1)
    el = a / h**2 * np.ones(m - 1)
    beta = a / h**2
    k1, Wmat, Tmat = kernel_ops(G0, N, h)
    cvec = cvec0.copy()
    # v2 = A0^{-1} e_m
    r2 = np.zeros(m); r2[-1] = 1.0
    v2 = _thomas(den, cp, bl, r2)
    # --- 时间推进
    nu = np.zeros(nt + 1); Uhist = np.zeros(nt + 1)
    Uhist[0] = U0
    nu[0] = np.sqrt(wq @ (u**2))
    diverged = False
    tt = np.arange(nt + 1) * dt
    snap_t, snap_u = [], []
    if recordEvery and recordEvery > 0:
        snap_t.append(0.0); snap_u.append(u.copy())
    for n in range(1, nt + 1):
        Un = Uhist[n - 1]
        if scheme == "explicit":
            un = u.copy()
            u[1:N] = un[1:N] + dt * ((un[2:N+1] - 2 * un[1:N] + un[0:N-1]) / h**2 + lamv[1:N] * un[1:N])
            u[N] = Un; u[0] = 0.0
        else:
            v = u[1:N]
            rhs = ed * v
            rhs[:-1] += eu * v[1:]
            rhs[1:] += el * v[:-1]
            uNn = cvec @ v
            rhs[-1] += beta * uNn
            v1 = _thomas(den, cp, bl, rhs)
            v = v1 + v2 * (beta * (cvec @ v1) / (1 - beta * (cvec @ v2)))
            u[1:N] = v; u[N] = cvec @ v
        Uhist[n] = float(wq @ (k1 * u))   # 控制律（推进后用 u^{n+1} 计 U^{n+1}）
        nu[n] = np.sqrt(wq @ (u**2))
        if recordEvery and recordEvery > 0 and (n % recordEvery == 0 or n == nt):
            snap_t.append(tt[n]); snap_u.append(u.copy())
        if adaptive:
            w = u - Wmat @ u
            nw2 = wq @ (w**2)
            phi = gamma * u / (1 + nw2) * (w - Tmat @ w)
            stop = (np.abs(lamhat) >= Lproj - 1e-12) & (phi * lamhat > 0)
            phi[stop] = 0.0
            lamhat = np.clip(lamhat + dt * phi, -Lproj, Lproj)
            if n % updateEvery == 0:
                G = controller_kernel_solver_box(lamhat, N)
                k1, Wmat, Tmat = kernel_ops(G, N, h)
                cvec = boundary_coeff(k1, wq, N)
        if not np.isfinite(nu[n]) or np.max(np.abs(u)) > 1e8:
            diverged = True; nu[n:] = np.nan; break
    # t90 = inf{ t : ||u|| <= thr }；t90_hold > 0 时要求"连续 t90_hold 个时间点都低于阈值"，
    # 用于排除"波浪状下探后反弹"导致的偏早判定（默认 0 = 首次低于阈值，与文献一致）。
    thr = t90_frac * nu[0]
    below = np.isfinite(nu) & (nu <= thr)
    if t90_hold and t90_hold > 0:
        k_hold = np.convolve(below.astype(int), np.ones(t90_hold, int), "valid")
        idx = np.where(k_hold >= t90_hold)[0]
        k90 = idx[0] if idx.size else None
    else:
        idx = np.where(below)[0]
        k90 = idx[0] if idx.size else None
    t90 = tt[k90] if k90 is not None else np.nan
    return dict(t90=float(t90), Umax=float(np.nanmax(np.abs(Uhist))),
                nu=nu, t=tt, diverged=diverged,
                lamdiff=float(np.max(np.abs(lamhat - lamv))), nt=nt, dt=dt,
                Uhist=Uhist, t90_hold=t90_hold,
                snap_t=np.asarray(snap_t), snap_u=np.asarray(snap_u),
                x=xj, lam=lamv)


def _to_profile(v, xj, N):
    """标量 -> 常值剖面；可调用 -> 采样；数组 -> 校验长度。"""
    if callable(v):
        out = np.asarray(v(xj), dtype=float).ravel()
    else:
        arr = np.asarray(v, dtype=float).ravel()
        out = arr if arr.size > 1 else np.full(N + 1, float(arr[0]))
    if out.size != N + 1:
        raise ValueError(f"lambda 剖面长度应为 {N+1}，得到 {out.size}")
    return out.copy()


def _thomas(den, cp, bl, rhs):
    """三对角求解（den/cp 为预分解的 Thomas 因子，bl 为下次对角）。"""
    m = rhs.size
    d = np.zeros(m)
    d[0] = rhs[0] / den[0]
    for i in range(1, m):
        d[i] = (rhs[i] - bl[i - 1] * d[i - 1]) / den[i]
    x = np.zeros(m)
    x[-1] = d[-1]
    for i in range(m - 2, -1, -1):
        x[i] = d[i] - cp[i] * x[i + 1]
    return x


# ============================================================ 5. 冻结谱（粗模型）


"""冻结自适应(gamma=0)时的闭环谱 —— 物理粗模型（一次 eig，约 10 ms）。"""


def trapz_weights(N):
    """复合梯形权 wq（唯一来源）。"""
    h = 1.0 / N
    wq = h * np.ones(N + 1); wq[0] = h / 2; wq[-1] = h / 2
    return wq


def kernel_coeff(lamhat0, N):
    """u_N = cvec @ u[1:N] 的系数（与边界系数同一来源，避免两处公式漂移）。"""
    G = controller_kernel_solver_box(np.full(N + 1, float(lamhat0)), N)
    k1 = G[N, :].copy()                      # 物理坐标：k(1, y_l) = G[N, l]
    return boundary_coeff(k1, trapz_weights(N), N)


def spectrum_mu(lam, N, cvec):
    """给定真值 λ（长度 N+1），返回闭环（冻结核）主特征值 max Re μ。"""
    h = 1.0 / N
    m = N - 1
    lam_in = np.asarray(lam, dtype=float)[1:N]
    A = np.zeros((m, m))
    idx = np.arange(m)
    A[idx, idx] = -2.0 / h**2 + lam_in
    A[idx[:-1], idx[:-1] + 1] = 1.0 / h**2
    A[idx[1:], idx[1:] - 1] = 1.0 / h**2
    A[m - 1, :] += (1.0 / h**2) * cvec
    mu = np.max(np.real(sla.eigvals(A, check_finite=False)))
    return mu


# ============================================================ 6. 评估封装与问题实例化


"""本问题的具体实例化：把 λ(x)、真仿真、谱粗模型包成 framework 需要的三个函数。"""


class ReactorProblem:
    """管式反应器装填形状优化问题。

    真评估:   evaluator(X) -> t90（γ>0，开自适应；Inf = 右删失/发散）
    粗模型:   prior_fn(X)  -> log(ln10/|μ|)（γ=0 冻结谱；NaN = 谱不稳定）
    """
    def __init__(self, prob_cfg):
        self.p = prob_cfg
        self.cvec = kernel_coeff(prob_cfg.lamhat0, prob_cfg.N)   # 核只依赖先验 λ̂0
        self.n_eval = 0
        self.log = []

    # ---- 真仿真
    def evaluator(self, X):
        X = np.atleast_2d(X)
        out = np.empty(len(X))
        xj = np.linspace(0.0, 1.0, self.p.N + 1)
        for i, x in enumerate(X):
            # 物理可行性：λ_min < 0 表示局部反应项成了"吸收"，不是本问题允许的装填
            if getattr(self.p, "lam_nonneg", True):
                lam_chk = lam_profile(self.p.a, x[0], x[1], x[2], xj)
                if lam_chk.min() < 0.0:
                    out[i] = np.inf
                    self.n_eval += 1
                    self.log.append(dict(b=float(x[0]), k=float(x[1]), phi=float(x[2]),
                                         t90=np.inf, Umax=np.nan, lamdiff=np.nan))
                    continue
            t90, info = sim_t90(x[0], x[1], x[2], a=self.p.a, N=self.p.N, T=self.p.T,
                                M=self.p.M, gamma=self.p.gamma, lamhat0=self.p.lamhat0,
                                Lproj=self.p.Lproj, t90_frac=self.p.t90_frac)
            out[i] = t90
            self.n_eval += 1
            self.log.append(dict(b=float(x[0]), k=float(x[1]), phi=float(x[2]),
                                 t90=float(t90), Umax=info["Umax"],
                                 lamdiff=info["lamdiff"]))
        return out

    # ---- 粗模型（谱）
    def prior_fn(self, X):
        X = np.atleast_2d(X)
        xj = np.linspace(0, 1, self.p.N + 1)
        out = np.full(len(X), np.nan)
        for i, x in enumerate(X):
            lam = lam_profile(self.p.a, x[0], x[1], x[2], xj)
            if getattr(self.p, "lam_nonneg", True) and lam.min() < 0.0:
                out[i] = np.nan            # 谱侧也判不可行（无信息）
                continue
            mu = spectrum_mu(lam, self.p.N, self.cvec)
            if mu < 0:
                out[i] = np.log(np.log(10) / abs(mu))
        return out

    # ---- 高保真复核
    def verify(self, x, N_hi=200, M_hi=4000):
        return sim_t90(x[0], x[1], x[2], a=self.p.a, N=N_hi, T=self.p.T, M=M_hi,
                       gamma=self.p.gamma, lamhat0=self.p.lamhat0, Lproj=self.p.Lproj,
                       t90_frac=self.p.t90_frac)


def make_problem(**kw):
    from core.config import ProblemConfig
    return ReactorProblem(ProblemConfig(**kw))