import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""自检：Python 核 vs MATLAB kernel_box；谱 vs MATLAB spec_mu。"""
import numpy as np
from core.physics import controller_kernel_solver_box
from core.physics import kernel_coeff, spectrum_mu
from core.paths import DATA_DIR

DATA_DIR.mkdir(parents=True, exist_ok=True)
N = 100
lam = 20.0 + 12.0*np.sin(2*np.pi*np.linspace(0,1,N+1) + np.pi)
G = controller_kernel_solver_box(lam, N)
np.save(DATA_DIR / 'G_py.npy', G)                  # 供 MATLAB 对比（写到 data/，不入库）
cvec = kernel_coeff(20.0, N)
mu = spectrum_mu(lam, N, cvec)
print(f"kernel 形状 {G.shape}, 有限 {np.isfinite(G).all()}")
print(f"k(1,0)={G[N,0]:.6e}  k(1,0.5)={G[N,N//2]:.6f}")
print(f"cvec 范数 {np.linalg.norm(cvec):.6f}")
print(f"mu = {mu:.6f}   (MATLAB 参考 -25.246)")
