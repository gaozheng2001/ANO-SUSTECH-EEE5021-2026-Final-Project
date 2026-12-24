"""作图（300 dpi）：收敛曲线、最优 λ(x)、best-so-far 对比。"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core.physics import lam_profile

plt.rcParams.update({"font.size": 11, "axes.grid": True, "grid.alpha": 0.3})


def plot_flow(res, prob_cfg, paths, name="fig_flow"):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axes[0]
    ax.semilogy(np.arange(1, res.n_eval + 1), res.best_so_far, "o-", ms=3, lw=1.4, color="C0")
    ax.set_xlabel("true simulations"); ax.set_ylabel(r"best $t_{90}$ so far [s]")
    ax.set_title(f"convergence (B={res.n_eval}, {res.wall:.0f} s)", fontsize=10)
    ax = axes[1]
    x = np.linspace(0, 1, 400)
    b, k, ph = res.best_x
    ax.plot(x, lam_profile(prob_cfg.a, b, k, ph, x), lw=2, color="C3",
            label=fr"optimum: b={b:.2f}, k={k:.2f}, $\varphi$={ph:.2f}")
    ax.axhline(prob_cfg.a, ls="--", color="gray", lw=1, label=fr"mean $a$={prob_cfg.a:g}")
    ax.set_xlabel("x"); ax.set_ylabel(r"$\lambda(x)$"); ax.set_title("optimal axial profile", fontsize=10)
    ax.legend(fontsize=8)
    fig.tight_layout()
    p = os.path.join(paths.figures, f"{name}.png")
    fig.savefig(p, dpi=300); plt.close(fig)
    return p


def plot_compare(results, paths, name="fig_compare", ref=None, xlabel="true simulations"):
    """results: {label: [best_so_far per seed, ...]}"""
    fig, ax = plt.subplots(figsize=(6.6, 4.1))
    for i, (lab, runs) in enumerate(results.items()):
        runs = np.asarray(runs)
        it = np.arange(1, runs.shape[1] + 1)
        med = np.median(runs, axis=0)
        c = f"C{i}"
        ax.plot(it, med, lw=1.8, color=c, label=lab)
        ax.fill_between(it, np.percentile(runs, 25, axis=0), np.percentile(runs, 75, axis=0),
                        color=c, alpha=0.15, lw=0)
    if ref is not None:
        ax.axhline(ref, color="k", ls=":", lw=1)
        ax.text(1.5, ref * 1.01, f"grid optimum {ref:.4f}", fontsize=9)
    ax.set_xlabel(xlabel); ax.set_ylabel(r"best $t_{90}$ so far [s]")
    ax.set_yscale("log"); ax.legend(fontsize=9)
    fig.tight_layout()
    p = os.path.join(paths.figures, f"{name}.png")
    fig.savefig(p, dpi=300); plt.close(fig)
    return p
