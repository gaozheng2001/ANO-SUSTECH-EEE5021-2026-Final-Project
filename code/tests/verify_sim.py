import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
"""端到端对拍：Python sim vs MATLAB sim_closedloop（同一组参数）。"""
import numpy as np
from core.physics import sim_closedloop

def lam_of(a, b, k, ph):
    def f(x):
        I = (np.cos(ph) - np.cos(2*np.pi*k + ph)) / (2*np.pi*k)
        return (a - b*I) + b*np.sin(2*np.pi*k*np.asarray(x) + ph)
    return f

print(f"{'case':28s} {'py t90':>8s} {'py Umax':>8s} {'py lamdiff':>10s}")
for (a,b,k,ph) in [(20,12,1,np.pi), (20,8,2,0.0), (20,4,4,0.0)]:
    for gm, lh0 in [(0.0, 20.0), (1.0, 10.0)]:
        r = sim_closedloop(lam_of(a,b,k,ph), N=100, T=2.0, dt=1e-3,
                           gamma=gm, lamhat0=lh0, Lproj=50.0)
        print(f"b={b} k={k} phi={ph:.2f} g={gm} l0={lh0:4.0f}  {r['t90']:8.4f} {r['Umax']:8.3f} {r['lamdiff']:10.4f}")
