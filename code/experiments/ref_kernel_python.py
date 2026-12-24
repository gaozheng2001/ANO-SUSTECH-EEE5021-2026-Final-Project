#!/usr/bin/env python3
"""ref_kernel_python.py — 生成参考增益核（box 二阶格式），供 MATLAB 侧交叉验证。

本文件内嵌 `controller_kernel_solver_box` 的自包含实现（二阶箱式格式：特征坐标
ξ=x+y, η=x−y 下逐反对角线推进，右端四点各取各自 y 处的 λ）。`code/legacy/matlab/
kernel_box.m` 的 `'box4'` 分支与之对应；本脚本用于**逐点核对移植是否正确**
（应当一致到机器精度，只剩浮点累加顺序差异）。

用法（在 code/ 下）：
    python experiments/ref_kernel_python.py
输出（写入 ../data/，不入库）：
    ref_kernel_<tag>_N<N>.csv      下三角矩阵 k(x_i, y_j)（上三角置 0）
    ref_kernel_<tag>_N<N>_lam.csv  λ 在 x_j = j/N 上的值
"""
import os

import numpy as np
from numba import njit


@njit(cache=True, fastmath=True)
def _char_diag_and_lambda(B_values, N, L):
    """对角线数据 k(x,x) = -1/2 ∫_0^x B，以及 B 在半格点 y = m h / 2 上的值。"""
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
    """二阶盒式格式求解 k_xx - k_yy = B(y) k（0 <= y <= x <= L），返回下三角 (N+1)x(N+1)。"""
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


_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(_ROOT, "data")
os.makedirs(OUT, exist_ok=True)

CASES = {
    "cos": lambda x: 20.0 + 8.0 * np.cos(np.pi * x),                 # 本项目主算例
    "t9": lambda x: 25.0 * np.cos(9.0 * np.arccos(np.clip(x, 0, 1))) + 25.0,  # 尖锐算例
    "const25": lambda x: 25.0 + 0.0 * x,
}
N = 100
xj = np.arange(N + 1) / N

for tag, f in CASES.items():
    lam = f(xj)
    k = controller_kernel_solver_box(lam, N, 1.0)
    fk = os.path.join(OUT, f"ref_kernel_{tag}_N{N}.csv")
    fl = os.path.join(OUT, f"ref_kernel_{tag}_N{N}_lam.csv")
    np.savetxt(fk, k, delimiter=",")
    np.savetxt(fl, lam, delimiter=",")
    print(f"{tag:8s} lam in [{lam.min():.3f}, {lam.max():.3f}]  "
          f"k in [{k.min():.4f}, {k.max():.4f}]  -> {fk}")
