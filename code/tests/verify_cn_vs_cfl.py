import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""CN（隐式）vs CFL 显式（前向 Euler）的交叉验证 + CN 的 M 收敛扫描。

两组：
  A. gamma=0（核只解一次）—— 验证时间推进本身
  B. gamma>0（每步重解核）—— 验证自适应路径（用小 N 省时）
"""
import time
import numpy as np
from core.physics import sim_closedloop


def lam_of(a, b, k, ph):
    def f(x):
        I = (np.cos(ph) - np.cos(2*np.pi*k + ph)) / (2*np.pi*k)
        return (a - b*I) + b*np.sin(2*np.pi*k*np.asarray(x) + ph)
    return f


def run(tag, **kw):
    t0 = time.perf_counter()
    r = sim_closedloop(**kw)
    el = time.perf_counter() - t0
    cfl = r['dt'] / (1.0 / kw['N'])**2
    print(f"{tag:34s} M={r['nt']:>8d} dt={r['dt']:.2e} dt/h^2={cfl:5.3f} "
          f"t90={r['t90']:8.4f} Umax={r['Umax']:7.3f} ({el:6.1f}s)")
    return r


print("=" * 100)
print("A. gamma=0（冻结核）：CN 的 M 收敛 + 与 CFL 显式对比   [N=100, T=2, b=12,k=1,phi=pi]")
print("=" * 100)
lam = lam_of(20, 12, 1, np.pi)
ref = None
for M in (500, 1000, 2000, 4000):
    r = run(f"CN   M={M}", lam=lam, N=100, T=2.0, dt=2.0/M, gamma=0.0, lamhat0=20.0)
    if M == 4000:
        ref = r['t90']
exp = run("explicit (CFL)", lam=lam, N=100, T=2.0, dt=1.0, gamma=0.0, lamhat0=20.0,
          scheme="explicit")
print(f"-> 显式 vs CN(M=4000) 相对差: t90 {abs(exp['t90']-ref)/ref*100:.3f}%  "
      f"Umax {abs(exp['Umax']-1.214)/1.214*100:.3f}%")

print()
print("=" * 100)
print("B. gamma=1, lamhat0=10（每步重解核）：CN vs CFL 显式   [N=50, T=1]")
print("=" * 100)
lam = lam_of(20, 12, 1, np.pi)
r1 = run("CN   M=1000", lam=lam, N=50, T=1.0, dt=1e-3, gamma=1.0, lamhat0=10.0, Lproj=50.0)
r2 = run("CN   M=4000", lam=lam, N=50, T=1.0, dt=2.5e-4, gamma=1.0, lamhat0=10.0, Lproj=50.0)
r3 = run("explicit (CFL)", lam=lam, N=50, T=1.0, dt=1.0, gamma=1.0, lamhat0=10.0, Lproj=50.0,
         scheme="explicit")
print(f"-> 显式 vs CN(M=4000): t90 {abs(r3['t90']-r2['t90'])/r2['t90']*100:.3f}%  "
      f"Umax {abs(r3['Umax']-r2['Umax'])/r2['Umax']*100:.3f}%  "
      f"lamdiff {r2['lamdiff']:.4f} vs {r3['lamdiff']:.4f}")
