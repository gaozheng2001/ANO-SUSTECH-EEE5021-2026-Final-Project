"""一维敏感性分析：相位公差窗口、自适应增益 γ。"""
import numpy as np
from core.physics import sim_t90


def phase_tolerance(prob, b, k, n=24, model_cfg=None, model_frac=1.05):
    """固定 (b,k) 扫 φ，给出公差窗口（保持 model_frac × 最小值 以内的 φ 区间）。"""
    phis = np.linspace(0, 2 * np.pi, n + 1)[:-1]
    F = prob.evaluator(np.array([[b, k, p] for p in phis]))
    fin = np.isfinite(F)
    if not fin.any():
        return dict(phis=phis, t90=F, best_phi=np.nan, t90_min=np.nan,
                    window=(np.nan, np.nan), width_deg=0.0, feasible_frac=0.0)
    best = int(np.nanargmin(F))
    thr = F[best] * model_frac
    ok = fin & (F <= thr)
    lo, hi = phis[ok].min(), phis[ok].max()
    return dict(phis=phis, t90=F, best_phi=float(phis[best]), t90_min=float(F[best]),
                window=(float(lo), float(hi)),
                width_deg=float(np.degrees(hi - lo)),
                feasible_frac=float(fin.mean()))


def gamma_sensitivity(prob_cfg, b, k, ph, gammas=(0.1, 0.3, 1.0, 3.0, 10.0)):
    """固定最优形状扫 γ（自适应增益），看 t90 / Umax 是否敏感。"""
    rows = []
    for gm in gammas:
        t90, info = sim_t90(b, k, ph, a=prob_cfg.a, N=prob_cfg.N, T=prob_cfg.T,
                            M=prob_cfg.M, gamma=gm, lamhat0=prob_cfg.lamhat0,
                            Lproj=prob_cfg.Lproj)
        rows.append(dict(gamma=float(gm), t90=float(t90), Umax=float(info["Umax"]),
                         lamdiff=float(info["lamdiff"])))
    return rows
