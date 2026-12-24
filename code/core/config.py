"""问题与优化的参数配置（集中管理，避免散落在脚本里）。"""
from dataclasses import dataclass, field
import numpy as np


@dataclass
class ProblemConfig:
    """物理问题与仿真保真度。"""
    a: float = 20.0                 # 平均反应速率 ∫λ dx = a（外生给定）
    lamhat0: float = 20.0           # 控制器先验（= 均值 a：只知平均，不知形状）
    gamma: float = 1.0              # 自适应增益（固定，不进决策空间）
    Lproj: float = 50.0             # λ̂ 投影界
    A: float = 50.0                 # λ 的物理上界（λ_max ≤ A）
    N: int = 100                    # 空间网格
    T: float = 2.0                  # 时程
    M: int = 2000                   # 时间步数（dt = T/M；dt/h^2 = 10，已验证收敛）
    t90_frac: float = 0.1           # 判据：‖u‖ ≤ 0.1‖u0‖
    lam_nonneg: bool = True         # λ_min<0 判物理不可行（重偏置下非整数 k 可能轻微为负）

    @property
    def dt(self):
        return self.T / self.M

    @property
    def lb(self):
        return np.array([0.0, 1.0, 0.0])          # b, k, phi

    @property
    def ub(self):
        """b 的上界由物理约束决定：λ_min = a − b ≥ 0 且 λ_max = a + b ≤ A。

        ⇒ b ≤ min(a, A − a)。（早期固定 b≤12 会截掉真正的最优：实测 b≈16–18 更快。）
        """
        bmax = max(0.1, min(self.a, self.A - self.a))
        return np.array([bmax, 4.0, 2 * np.pi])


# ===== 最终主流程（终期汇报 P6/P13：纯谱 top-12 初始 + PI 采集 + L-BFGS-B + polish）=====
# 消融/对比实验（ablation / mf_benchmark / run_parallel / tests）会显式传 ei / polish=False
FINAL_METHOD = "surrogate_prior_top"
FINAL_ACQ = "pi"
FINAL_POLISH = True


@dataclass
class OptConfig:
    """优化预算与策略超参。"""
    B: int = 60                     # 真实仿真预算（所有方法统一计数）
    n_pool: int = 1000              # 候选池大小（LHS）
    n_init: int = 12                # 精筛后先做真仿真的点数
    seed: int = 0
    n_local_starts: int = 5         # EI 连续局部优化的起点数（取自池内 EI 前 k）
    phi_circular: bool = True       # φ 用 (cos,sin) 编码（False = 欧氏 φ，消融对照）
    dedup_starts: bool = True       # EI 起点按归一化距离去重（False = 直接取前 k，消融对照）
    constrained_ei: bool = True     # 约束 EI（× p_valid）；False = 无约束 EI（消融对照）
    local_opt: str = "lbfgsb"       # "lbfgsb"（连续优化 EI）或 "grid"（池上 argmax，消融对照）
    polish: bool = FINAL_POLISH     # 默认 True（最终主流程）；消融/对比显式传 False
    acq: str = FINAL_ACQ            # 默认 "pi"（最终主流程）；消融/对比显式传 "ei"
    gp_alpha: float = 1e-10         # 确定性仿真 → 极小噪声
    verbose: bool = True


@dataclass
class Paths:
    """产物目录（data / figures / logs）。"""
    root: str = "."
    data: str = field(default="", init=False)
    figures: str = field(default="", init=False)
    logs: str = field(default="", init=False)

    def __post_init__(self):
        import os
        for name in ("data", "figures", "logs"):
            setattr(self, name, os.path.join(self.root, name))
            os.makedirs(getattr(self, name), exist_ok=True)
