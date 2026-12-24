"""生成中期 slides 用的图：最优 λ(x) + 两个算例的收敛曲线（口径与 demo 一致）。"""
import os, sys
from core.paths import MPLCONFIG_DIR, PROJECT_ROOT
os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from core import physics

def build(dst_path=None):
    """生成中期图（λ(x) + 收敛曲线）。注意用点是旧的 b=19.456/k=1.079/φ=2.356。"""
    A, N, T, M, GAMMA = 20.0, 100, 2.0, 2000, 1.0
    # 口径：最优 = b=19.456, k=1.079, phi=2.356（相位精扫，t90=0.087）；均匀 = b=0（t90=0.245）
    CASES = [("uniform", 0.0, 1.0, 0.0, "uniform  $\\lambda\\equiv 20$", "C7"),
             ("optimal", 20.0, 1.0, 2.554, "optimized  $b\\approx a$", "C3")]

    plt.rcParams.update({"font.size": 9, "axes.grid": True, "grid.alpha": 0.3,
                         "axes.unicode_minus": False})
    fig, axes = plt.subplots(1, 2, figsize=(10.0, 3.5))
    out = {}
    for key, b, k, ph, lab, col in CASES:
        lam = lambda x, _b=b, _k=k, _p=ph: physics.lam_profile(A, _b, _k, _p, x)
        r = physics.sim_closedloop(lam, N=N, T=T, dt=T/M, gamma=GAMMA, lamhat0=A)
        out[key] = r
        axes[0].plot(r["t"], r["nu"], color=col, lw=2, label=f"{lab}   $t_{{90}}$={r['t90']:.3f}s")
        axes[1].plot(r["x"], r["lam"], color=col, lw=2, label=lab)

    thr = 0.1 * out["uniform"]["nu"][0]
    axes[0].axhline(thr, color="k", ls="--", lw=1, alpha=0.55)
    axes[0].text(0.02, thr * 1.25, "10% threshold", fontsize=7.5, color="k", alpha=0.8)
    axes[0].set_yscale("log"); axes[0].set_xlim(0, 0.5); axes[0].set_ylim(1e-4, 1)
    axes[0].set_xlabel("t  [s]"); axes[0].set_ylabel(r"$\|u(\cdot,t)\|_{L^2}$")
    axes[0].set_title("decay of $\\|u\\|_{L^2}$  (log axis)", fontsize=9.5)
    axes[0].legend(fontsize=8, loc="lower left")
    for t90, col in ((out["uniform"]["t90"], "C7"), (out["optimal"]["t90"], "C3")):
        axes[0].axvline(t90, color=col, ls=":", lw=1, alpha=0.7)

    axes[1].axhline(A, color="gray", ls="--", lw=1, alpha=0.7)
    axes[1].set_xlim(0, 1); axes[1].set_xlabel("x   (inlet $\\to$ heat exchanger)")
    axes[1].set_ylabel(r"$\lambda(x)$"); axes[1].set_title("axial profile of $\\lambda(x)$", fontsize=9.5)
    axes[1].legend(fontsize=8, loc="upper left")

    fig.tight_layout()
    dst = dst_path or os.path.join(PROJECT_ROOT, "figures", "viz", "fig_optimal_shape.png")
    d = os.path.dirname(dst)
    if d:
        os.makedirs(d, exist_ok=True)
    fig.savefig(dst, dpi=300)
    print("saved", os.path.abspath(dst))
    for k, r in out.items():
        print(f"  {k}: t90={r['t90']:.4f}  Umax={r['Umax']:.3f}  lam=[{r['lam'].min():.2f},{r['lam'].max():.2f}]")
    return dst


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="中期历史图（λ(x) + 收敛曲线）")
    ap.add_argument("--out", default="")
    return build(ap.parse_args(argv).out or None)


if __name__ == "__main__":
    raise SystemExit(main())
