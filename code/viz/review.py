"""P0 评审图：修掉现有静态图的视觉硬伤（对应 report/viz-kit/review-assessment.md）。

每张图都是"读 data/ 存档 → 出图"，不重跑优化；输出统一到 figures/viz/。

    python main.py viz review          # 六张全出
    python main.py viz tolerance       # 相位公差（相对相位 + 不可行区上移）
    python main.py viz sweeps          # 三联扫描图（N/γ 加 ±5% 带）
    python main.py viz cost            # 成本-精度帕累托
    python main.py viz xt              # 均匀 vs 最优的 x-t 时空热图
    python main.py viz calib           # β 校准对角线图
    python main.py viz ak              # (a,k) 热图 + k*(a)/b*(a) 轨迹
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from core.paths import DATA_DIR, PROJECT_ROOT
from viz.style import C, save, setup


def _load(*parts):
    with open(os.path.join(DATA_DIR, *parts), encoding="utf-8") as fh:
        return json.load(fh)


def _out(name, out=None):
    return out or name


# ---------------------------------------------------------------- 1. 相位公差
def plot_tolerance(out=None):
    """相对相位 Δφ（以 φ* 为原点）+ 不可行点移到顶部“发散区”。"""
    import matplotlib.pyplot as plt
    setup()
    d = _load("sensitivity.json")
    ph = d["phase"]
    phi = np.asarray(ph["phis"], float)
    t90 = np.asarray(ph["t90"], float)
    # 原点取该 (b,k) 下的最优 φ（d["phi"]=2.61），不是扫描格点上的 argmin（2.36）；
    # 扫描是平底 [2.36, 2.62]，用最优 φ 作原点时窗口就是 −14.5°/+0.5°
    best, tmin = float(d.get("phi", ph["best_phi"])), float(ph["t90_min"])
    lo, hi = (float(v) for v in ph["window"])
    dphi = (phi - best + np.pi) % (2 * np.pi) - np.pi
    deg = np.degrees(dphi)
    ok = np.isfinite(t90)

    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    # 顶部“发散区”：不可行点不再画在 0.06 附近（那会比最优线还低，误导读者）
    ymax = max(t90[ok].max(), tmin * 1.25)
    top0, top1 = ymax * 1.25, ymax * 1.65
    ax.axhspan(top0, top1, color=C["red"], alpha=0.07, lw=0)
    bad = ~ok
    if bad.any():
        ax.scatter(deg[bad], np.full(bad.sum(), np.sqrt(top0 * top1)), marker="x", s=46,
                   color=C["red"], zorder=5, label="diverged ($t_{90}=\\infty$)")

    ax.plot(deg[ok], t90[ok], "-o", ms=4, lw=1.6, color=C["blue"], label="φ sweep")
    ax.scatter([0], [tmin], s=150, marker="*", c=C["gold"], edgecolors="k", zorder=6,
               label="optimum $\\varphi^*$")
    ax.axvspan(np.degrees(lo - best), np.degrees(hi - best), color=C["green"], alpha=0.14,
               lw=0, label=f"{ph['width_deg']:.1f}° window")
    ax.axhline(tmin * 1.05, ls=":", lw=1.1, color=C["green"])
    ax.set_yscale("log")
    ax.set_xlim(-180, 180)
    ax.set_ylim(min(tmin * 0.88, t90[ok].min() * 0.88), top1 * 1.05)
    ax.set_xticks([-180, -90, 0, 90, 180])
    ax.set_xlabel("relative phase $\\Delta\\varphi$ (deg, origin at $\\varphi^*$)")
    ax.set_ylabel("$t_{90}$ (s, log)")
    ax.set_title(f"Phase tolerance: {ph['width_deg']:.1f}° window, "
                 f"{ph['feasible_frac']*100:.0f}% feasible phases (diverged points moved to top)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8.5, frameon=False, loc="upper center",
              bbox_to_anchor=(0.5, -0.17), ncol=4)
    return save(fig, _out("fig_tolerance_relphase.png", out))


# ---------------------------------------------------------------- 2. 三联扫描
def plot_sweeps(out=None):
    """a / N / gamma 三组扫描：中/右两张加 ±5% 带，避免“假剧烈震荡”。"""
    import matplotlib.pyplot as plt
    setup()
    fig, axes = plt.subplots(1, 3, figsize=(15.2, 4.3))
    meta = [("a-scan", "a", "$a$ (mean reaction rate)", "a-scan (41 settings)"),
            ("N-scan", "N", "$N$ (spatial grid)", "N-scan (3 settings)"),
            ("gamma-scan", "gamma", "$\\gamma$ (adaptation gain)", "gamma-scan (5 settings)")]
    spreads = {}
    for ax, (scan, axis, xlabel, title) in zip(axes, meta):
        d = _load("sweeps", scan, "index.json")
        rows = sorted(d["rows"], key=lambda r: r["value"])
        x = np.array([r["value"] for r in rows], float)
        y = np.array([r["best_f"] for r in rows], float)
        ax.plot(x, y, "-o", ms=5.5, lw=1.8, color=C["blue"])
        i = int(np.argmin(y))
        ax.scatter([x[i]], [y[i]], s=130, marker="*", c=C["gold"], edgecolors="k", zorder=5)
        if scan == "a-scan":
            ax.text(0.98, 0.06, f"best {y[i]:.4f} @ a={x[i]:g}", transform=ax.transAxes,
                    ha="right", va="bottom", fontsize=9, color=C["red"])
        else:
            spread = (y.max() / y.min() - 1) * 100
            spreads[axis] = spread
            ax.axhspan(y.min(), y.min() * 1.05, color=C["green"], alpha=0.16, lw=0,
                       label="±5% band")
            ax.axhline(y.min() * 1.05, ls=":", lw=1.0, color=C["green"])
            ax.annotate(f"total variation {spread:.1f}%", (0.98, 0.15), xycoords="axes fraction",
                        ha="right", fontsize=9.5, color=C["green"])
            ax.legend(fontsize=8.5, frameon=False, loc="upper right")
        # 三张图共用同一纵轴 —— 这样 N/γ 的“平”是真正看得出来的，不会被各自的
        # 自动缩放放大成“剧烈震荡”
        ax.set_ylim(0.075, 0.19)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("$t_{90}^*$ (s)")
        ax.set_title(title)
        ax.grid(alpha=0.3)
    fig.suptitle(
        "Best $t_{90}^*$ vs. each exogenous parameter (shared y-axis): $a$ dominates; "
        f"$N$ varies $t_{{90}}$ by {spreads['N']:.1f}% over its whole range, "
        f"$\\gamma$ by {spreads['gamma']:.1f}%", fontsize=11.5)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    return save(fig, _out("fig_sweeps_unified.png", out))


# ------------------------------------------------------------ 3. 成本-精度图
def plot_cost(out=None):
    """等效 F2 成本（log）vs $t_{90}$（log）：谁又快又好，一眼可见。"""
    import matplotlib.pyplot as plt
    setup()
    mf = _load("mf-benchmark.json")
    bl = _load("baselines-benchmark.json")
    b_cost = float(bl["config"].get("B", 60))
    pts = []
    for k, v in mf["summary"].items():
        pts.append(dict(name=k, cost=float(v["cost"]), med=float(v["median"]),
                        lo=float(v["best"]), hi=float(v["worst"]), kind="mf"))
    for k, v in bl["summary"].items():
        pts.append(dict(name=k, cost=b_cost, med=float(v["median"]),
                        lo=float(v["best"]), hi=float(v["worst"]), kind="bl"))
    # 同一方法（全 F2）在两边都有：只保留 mf 的 single_f2，避免重复
    pts = [p for p in pts if not (p["kind"] == "bl" and p["name"] == "surrogate_prior")]

    fig, ax = plt.subplots(figsize=(7.8, 4.8))
    NAME = {"single_f2": "all F2 (61)", "mf_f1": "all F1 (8.2)",
            "mixed_f1_f2": "mixed F1+F2 (12.2)", "lhs_f1": "LHS F1 (8.2)",
            "spectrum_only": "spectral only (1.0)", "smf": "SMF (60)",
            "pso": "PSO", "de": "DE", "lhs": "LHS", "random": "Random"}
    for p in pts:
        col = C["blue"] if p["kind"] == "mf" else C["gray"]
        mk = "o" if p["kind"] == "mf" else "s"
        ax.errorbar(p["cost"], p["med"], yerr=[[max(p["med"] - p["lo"], 1e-4)],
                                               [max(p["hi"] - p["med"], 1e-4)]],
                    fmt=mk, ms=7, capsize=3, lw=1.2, color=col,
                    mfc=(C["gold"] if p["name"] in ("mixed_f1_f2", "smf") else col),
                    mec=col, alpha=0.9, zorder=4)
        ax.annotate(NAME.get(p["name"], p["name"]), (p["cost"], p["med"]),
                    textcoords="offset points",
                    xytext=(7, -3), fontsize=8.6, color=col)
    # 帕累托前沿：成本升序、性能单调下降的点连线
    front, best = [], np.inf
    for p in sorted(pts, key=lambda q: q["cost"]):
        if p["med"] < best:
            best = p["med"]; front.append(p)
    ax.plot([p["cost"] for p in front], [p["med"] for p in front], "--",
            lw=1.3, color=C["red"], alpha=0.75, label="Pareto front")
    ax.axhline(0.245, ls=":", lw=1.1, color=C["slate"])
    ax.text(1.05, 0.245 * 1.02, "uniform fill 0.245 s", fontsize=8.8, color=C["slate"])
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("equivalent full-fidelity (F2) cost (evaluations, log)")
    ax.set_ylabel("$t_{90}$ (s, log; median + 5-seed range)")
    ax.set_title("Cost–accuracy: multi-fidelity strategies (blue) and baselines (gray)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8.8, frameon=False, loc="lower left")
    return save(fig, _out("fig_cost_accuracy.png", out))


# ------------------------------------------------------------ 4. x-t 时空热图
def _demo_data():
    cand = [PROJECT_ROOT / "report" / "midterm2" / "demo" / "demo_data.json",
            PROJECT_ROOT / "report" / "viz-kit" / "dataset" / "demo_data.json"]
    for p in cand:
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                return json.load(fh)
    raise FileNotFoundError("找不到 demo_data.json（先跑 python main.py export-demo）")


def plot_xt(out=None):
    """均匀 vs 最优装填：x（纵）–t（横）温度偏差场 + 左侧 λ(x) 轮廓。"""
    import matplotlib.pyplot as plt
    setup()
    d = _demo_data()
    cases = d["cases"][:2]
    # 初始场幅值为 1；固定 0–1 色标，两个算例才能直接比较“残留能量”
    vmax = 1.0
    fig = plt.figure(figsize=(13.2, 5.2))
    # 用绝对坐标排两列“λ 竖条 + 热图”：λ 条与热图之间固定留 0.010（figure 宽度），
    # 不再依赖 gridspec 的 wspace（窄条 + 宽图时它的实际间隙会变得很小）
    axes = []
    for i, c in enumerate(cases):
        x = np.asarray(c["x"], float); t = np.asarray(c["t"], float)
        U = np.asarray(c["u"], float)                    # (帧, 空间)
        lam = np.asarray(c["lam"], float)
        x0 = 0.10 if i == 0 else 0.60                    # 热图左边缘
        sub = fig.add_axes([x0 - 0.045, 0.16, 0.035, 0.66])   # λ(x) 竖条
        ax = fig.add_axes([x0, 0.16, 0.34, 0.66], sharey=sub)
        axes.append(ax)
        sub.fill_betweenx(x, 0, lam, color=C["orange"], alpha=0.30, lw=0)
        sub.plot(lam, x, color=C["orange"], lw=1.2)
        sub.axvline(float(np.mean(lam)), ls=":", lw=0.9, color=C["slate"])
        sub.set_xlim(0, max(lam.max() * 1.15, 1.0))
        sub.set_xticks([])                      # λ 条不标刻度、不进标题行，避免任何贴字
        sub.set_yticks([])
        for s in ("top", "right"):
            sub.spines[s].set_visible(False)

        im = ax.pcolormesh(t, x, np.abs(U).T, shading="auto", cmap="magma_r",
                           vmin=0.0, vmax=1.0)
        ax.tick_params(labelleft=False)
        t90 = c.get("t90")
        if t90:
            ax.axvline(t90, color="k", ls="--", lw=1.2)
            ax.text(t90 + 0.015, x[-1] * 0.90, f"$t_{{90}}$={t90:.3f} s", fontsize=9,
                    va="top", ha="left",
                    bbox=dict(facecolor="white", alpha=0.75, edgecolor="none", pad=1.2))
        ax.set_xlim(0, 0.3)          # 0.3 s 之后两个算例都已进入肉眼不可见的稳定段
        ax.set_xlabel("$t$ (s)")
        label_en = {"uniform": "Uniform fill ($b=0$)", "optimal": "Optimal fill ($b\\approx a$)"}
        ax.set_title(label_en.get(c.get("key"), c["label"]), fontsize=10.5, pad=6)
        ax.grid(False)
    # y 轴标签放到 λ 条左侧（原来放在热图左侧会压到橙色竖条上）
    fig.text(0.020, 0.49, "$x$ (axial position)", rotation=90, va="center", ha="center", fontsize=11)
    cax = fig.add_axes([0.955, 0.16, 0.012, 0.66])
    cb = fig.colorbar(im, cax=cax)
    cb.set_label("$|u(x,t)|$ (deviation magnitude)")
    fig.suptitle("Mechanism: uniform fill keeps the mid-section active; optimal fill moves the "
                 "activity peak next to the right-end actuator (x≈0.84); "
                 "(orange bars = $\\lambda(x)$)", fontsize=11, y=0.95)
    return save(fig, _out("fig_xt_uniform_vs_optimal.png", out))


# ------------------------------------------------------------ 5. β 校准对角线
def plot_calib(out=None):
    """谱预测 vs 真值：双对数散点 + y=x + y=β_med·x。"""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter
    setup()
    d = _load("landscape-calib-a20.json")
    rows = d["rows"]; st = d["stats"]
    true = np.array([r["true"] for r in rows], float)
    pred = np.array([r["pred"] for r in rows], float)
    ok = np.isfinite(true) & np.isfinite(pred) & (true > 0) & (pred > 0)
    beta = float(st["beta_median"])
    fig, ax = plt.subplots(figsize=(5.6, 5.0))
    ax.scatter(true[ok], pred[ok], s=34, color=C["blue"], alpha=0.8,
               edgecolors="w", linewidths=0.5, label=f"calibration points (n={int(ok.sum())})")
    lim = [min(true[ok].min(), pred[ok].min()) * 0.75,
           max(true[ok].max(), pred[ok].max()) * 1.3]
    ax.plot(lim, lim, "-", lw=1.2, color=C["slate"], label="$y=x$")
    ax.plot(lim, np.array(lim) * beta, "--", lw=1.3, color=C["red"],
            label=f"$y={beta:.3f}x$ (median β)")
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ticks = [0.06, 0.08, 0.1, 0.15, 0.2, 0.3, 0.5]
    ax.set_xticks(ticks); ax.set_yticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    ax.set_xlabel("true $t_{90}^{true}$ (s, log)")
    ax.set_ylabel("spectral prediction $t_{90}^{spectrum}$ (s, log)")
    ax.set_title(f"Surrogate calibration: Spearman ρ={st['spearman']:.3f}, median β={beta:.3f}")
    ax.grid(alpha=0.3, which="major")
    ax.legend(fontsize=8.6, frameon=False, loc="upper left")
    # 标注大的 β 离群点（模态切换/主次特征值接近导致瞬态放大）；交替偏移避免叠字
    b = true / np.where(pred > 0, pred, np.nan)
    for n, i in enumerate(np.where(ok & ((b > 1.1) | (b < 0.95)))[0]):
        ax.annotate(f"β={b[i]:.2f}", (true[i], pred[i]), textcoords="offset points",
                    xytext=(7, 5) if n % 2 == 0 else (7, -11), fontsize=8, color=C["orange"])
    return save(fig, _out("fig_calibration.png", out))


# ------------------------------------------------------------ 6. (a,k) 热图
def plot_ak(out=None):
    """(a,k) 地势 + k*(a) 轨迹 + b*(a) 贴约束边界的小图。"""
    import matplotlib.pyplot as plt
    from scipy.ndimage import uniform_filter
    setup()
    rows = []
    for f in sorted(glob.glob(os.path.join(DATA_DIR, "landscape-a*.npz"))):
        d = np.load(f)
        a = float(d["meta"][0])
        nb, nk, nphi = (int(v) for v in d["shape"])
        g = np.asarray(d["t90"], float).reshape(nb, nk, nphi)
        rows.append((a, np.nanmin(g, axis=(0, 2)), np.asarray(d["k"], float)))
    rows.sort(key=lambda r: r[0])
    A = np.array([r[0] for r in rows]); K = rows[0][2]; T = np.vstack([r[1] for r in rows])
    smooth = uniform_filter(T, size=(3, 3), mode="nearest")   # 只给等高线用

    sc = _load("sweeps", "a-scan", "index.json")["rows"]
    a_best = np.array([r["value"] for r in sc], float)
    b_best = np.array([r["best_x"][0] for r in sc], float)
    k_best = np.array([r["best_x"][1] for r in sc], float)
    bmax = np.minimum(a_best, 50.0 - a_best)

    fig, ax = plt.subplots(figsize=(8.6, 5.6))
    im = ax.pcolormesh(K, A, T, shading="auto", cmap="viridis_r", rasterized=True)
    cs = ax.contour(K, A, smooth, levels=[0.09, 0.12, 0.15], colors="w", linewidths=1.0)
    ax.clabel(cs, inline=True, fontsize=8, fmt="%.2f")
    ax.plot(k_best, a_best, "-o", ms=4.5, lw=1.6, color="w", mec="k", mew=0.6,
            label="$k^*(a)$ (best per $a$)")
    ax.axhline(25, color=C["gold"], ls="--", lw=1.0, alpha=0.8)
    ax.set_xlim(0.94, 4.06)
    ax.set_xlabel("$k$ (wavenumber)"); ax.set_ylabel("$a$ (mean reaction rate)")
    ax.set_title("($a,k$) landscape: each cell = min over ($b,\\varphi$) of spectral $t_{90}$; white line = $k^*(a)$")
    cb = fig.colorbar(im, ax=ax, label="$t_{90}$ (s, spectral prediction)")
    ax.legend(fontsize=8.8, frameon=False, loc="upper right")

    # inset：b*(a) 一直贴着 b ≤ min(a, 50-a) 的边界
    ins = ax.inset_axes([0.56, 0.08, 0.40, 0.32])
    ins.plot(a_best, bmax, "--", lw=1.2, color=C["slate"], label="bound min(a,50-a)")
    ins.plot(a_best, b_best, "-o", ms=2.6, lw=1.2, color=C["orange"], label="$b^*(a)$")
    ins.set_xlabel("$a$", fontsize=7.5, labelpad=1)
    ins.set_ylabel("$b$", fontsize=7.5, labelpad=1)
    ins.tick_params(labelsize=7)
    ins.legend(fontsize=6.6, frameon=False, loc="lower left")
    ins.set_title("$b^*(a)$ on the bound", fontsize=8, pad=2)
    return save(fig, _out("fig_landscape_ak.png", out))




# ------------------------------------------------------------ 7. polish 消融
def plot_polish(out=None):
    """Polish (SMF-style pattern search on the surrogate): no-polish vs polish, 5 seeds."""
    import matplotlib.pyplot as plt
    setup()

    def _rows(name):
        d = _load(name)
        acc = {}
        for r in d["rows"]:
            acc.setdefault(r["method"], []).append(float(r["best_f"]))
        return acc

    base = _rows("design-benchmark.json")
    pol = _rows("polish-benchmark.json")
    smf = float(_load("baselines-benchmark.json")["summary"]["smf"]["median"])
    methods = ["surrogate_prior", "surrogate_prior_top"]
    labels = ["6+6 init", "pure-spectral\ntop-12"]
    rng = np.random.default_rng(0)

    fig, ax = plt.subplots(figsize=(7.4, 4.4))
    w = 0.34
    lo_all = [float(np.min(d[m])) for d in (base, pol) for m in methods]
    hi_all = [float(np.max(d[m])) for d in (base, pol) for m in methods]
    y0 = min(lo_all) * 0.995
    for j, (name, color, tag) in enumerate([(base, C["gray"], "no polish"),
                                           (pol, C["blue"], "with polish")]):
        xs = np.arange(len(methods)) + (j - 0.5) * w
        med = np.array([float(np.median(name[m])) for m in methods])
        lo = [float(np.min(name[m])) for m in methods]
        hi = [float(np.max(name[m])) for m in methods]
        # 柱从 y0 起画（不是从 0），否则 y 轴一截断柱子就变成大色块
        ax.bar(xs, med - y0, bottom=y0, width=w * 0.92, color=color, alpha=0.85,
               label=tag, zorder=2)
        ax.errorbar(xs, med, yerr=[np.array(med) - np.array(lo), np.array(hi) - np.array(med)],
                    fmt="none", ecolor="k", elinewidth=1.0, capsize=4, zorder=3)
        for x, m in zip(xs, methods):
            vals = name[m]
            ax.scatter(x + rng.uniform(-0.06, 0.06, len(vals)), vals, s=18,
                       color="w", edgecolors="k", linewidths=0.5, zorder=4)
            ax.text(x, np.median(vals) + 0.0006, f"{np.median(vals):.3f}",
                    ha="center", va="bottom", fontsize=8.6)
    ax.axhline(smf, ls="--", lw=1.2, color=C["red"], zorder=1)
    ax.text(1.42, smf + 0.0003, f"SMF {smf:.3f} (60 F2)", fontsize=8.4, color=C["red"],
            ha="right", va="bottom")
    ax.set_xticks(np.arange(len(methods)))
    ax.set_xticklabels(labels, fontsize=9.5)
    ax.set_ylabel("$t_{90}$ (s)")
    ax.set_ylim(y0, max(hi_all) * 1.012)
    ax.set_title("Polish on the surrogate: median (bar), 5-seed range (whisker), seeds (dots)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.8, frameon=False, loc="upper left")
    return save(fig, _out("fig_polish.png", out))



# ------------------------------------------------------------ 8. choice 3: 约束 EI
def plot_acq(out=None):
    """Constrained vs unconstrained EI: 5 seeds at a=20 and a=30 (bit-identical)."""
    import matplotlib.pyplot as plt
    setup(10)
    abl = _load("ablation.json")["rows"]
    c20 = [float(r["best_f"]) for r in abl if r["variant"] == "baseline"]
    u20 = [float(r["best_f"]) for r in abl if r["variant"] == "no_constrained"]
    c30 = [float(r["best_f"]) for r in _load("constrained-a30.json")["rows"]]
    u30 = [float(r["best_f"]) for r in _load("unconstrained-a30.json")["rows"]]

    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    w = 0.34
    rng = np.random.default_rng(0)
    allv = c20 + u20 + c30 + u30
    y0 = min(allv) * 0.985
    for j, (vals, color, tag) in enumerate([((c20, c30), C["blue"], "constrained EI"),
                                            ((u20, u30), C["orange"], "unconstrained EI")]):
        xs = np.arange(2) + (j - 0.5) * w
        med = [float(np.median(v)) for v in vals]
        ax.bar(xs, np.array(med) - y0, bottom=y0, width=w * 0.9, color=color, alpha=0.85,
               label=tag, zorder=2)
        for x, v in zip(xs, vals):
            ax.scatter(x + rng.uniform(-0.05, 0.05, len(v)), v, s=14, color="w",
                       edgecolors="k", linewidths=0.5, zorder=4)
            ax.text(x, y0 + 0.0007, f"{np.median(v):.3f}",
                    ha="center", va="bottom", fontsize=7.6, color="w")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["a = 20", "a = 30"], fontsize=9)
    ax.set_ylim(y0, max(allv) * 1.012)
    ax.set_ylabel("$t_{90}$ (s)", fontsize=9.5)
    ax.set_title("Constrained vs unconstrained EI: bit-identical", fontsize=9.8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.6, frameon=False, loc="upper right")
    return save(fig, _out("fig_acq_constraint.png", out))


# ------------------------------------------------------------ 9. choice 4: 内层优化
def plot_localopt(out=None):
    """Pool argmax (grid) vs L-BFGS-B: 5 seeds at a=20."""
    import matplotlib.pyplot as plt
    setup(10)
    grid = [float(r["best_f"]) for r in _load("localopt-benchmark.json")["rows"]]
    lbfgs = [float(r["best_f"]) for r in _load("design-benchmark.json")["rows"]
             if r["method"] == "surrogate_prior"]
    fig, ax = plt.subplots(figsize=(4.8, 2.7))
    allv = grid + lbfgs
    y0 = min(allv) * 0.985
    rng = np.random.default_rng(1)
    for j, (vals, color, tag) in enumerate([(grid, C["gray"], "pool argmax (grid)"),
                                            (lbfgs, C["blue"], "L-BFGS-B (top-5 EI starts)")]):
        med = float(np.median(vals))
        ax.bar([j], [med - y0], bottom=y0, width=0.42, color=color, alpha=0.85,
               label=tag, zorder=2)
        ax.errorbar([j], [med], yerr=[[med - min(vals)], [max(vals) - med]],
                    fmt="none", ecolor="k", elinewidth=1.0, capsize=4, zorder=3)
        ax.scatter(j + rng.uniform(-0.07, 0.07, len(vals)), vals, s=16, color="w",
                   edgecolors="k", linewidths=0.5, zorder=4)
        ax.text(j, y0 + 0.0007, f"{med:.3f}", ha="center", va="bottom", fontsize=8.2,
                color="w")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["grid", "L-BFGS-B"], fontsize=9)
    ax.set_ylim(y0, max(allv) * 1.012)
    ax.set_ylabel("$t_{90}$ (s)", fontsize=9.5)
    ax.set_title("Inner optimizer: grid vs L-BFGS-B (+7%)", fontsize=9.8)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.2, frameon=False, loc="upper right")
    return save(fig, _out("fig_localopt.png", out))

# ------------------------------------------------------------------ CLI
PLOTS = {"tolerance": plot_tolerance, "sweeps": plot_sweeps, "cost": plot_cost,
         "xt": plot_xt, "calib": plot_calib, "ak": plot_ak, "polish": plot_polish,
         "acq": plot_acq, "localopt": plot_localopt}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = list(PLOTS) + ["review"]
    if not argv or argv[0] in ("-h", "--help"):
        print("用法: python main.py viz <" + "|".join(cmds) + "> [--out 文件名]")
        print("      review = 六张全出（写 figures/viz/）")
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in cmds:
        print(f"未知 viz 子命令：{cmd}；可选 {cmds}", file=sys.stderr)
        return 2
    ap = argparse.ArgumentParser(description=f"viz {cmd}")
    ap.add_argument("--out", default="")
    args = ap.parse_args(rest)
    out = args.out or None
    if cmd == "review":
        for name, fn in PLOTS.items():
            print(f"\n== {name} ==")
            fn(out=None if not out else out.replace("-", f"-{name}-", 1))
    else:
        PLOTS[cmd](out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
