# 课程对齐：Lecture 10（功能代理）与 Lecture 11（物理代理 + 模型管理）

> 依据：ANO 课程第 10 周 Lecture 10、第 11 周 Lecture 11 的讲义。
> 目的：把本项目的方法**改用课程讲过的框架来表述**，让老师一眼看出"这门课的东西用上了"。

---

## 1. Lecture 10 讲了什么（关键页）

| 主题 | 要点 |
|---|---|
| 代理模型的定义 | 给 $f:X\to\mathbb{R}$ 造 $s:X\to\mathbb{R}$，要求 ①比 $f$ 便宜 ②解析性质更好（连续、可微） |
| **三分类（对我们最重要）** | **functional（数据驱动）**：回归、RBF、**Kriging**、NN；**physical（物理）**：等效电路、降阶模型、response correction、space mapping；**hybrid**：物理模型 + 数据驱动修正 |
| Kriging | 全局趋势 + 局部修正；相关函数 $R_{ij}$（修正 RBF），相关参数 $\theta_k$ 由**极大似然**求 |
| 其他 | RBF、神经网络（作为 functional 代理的另两种） |

**没说到的**：expected improvement / EGO / infill 判据几乎没讲（全文仅各 1 处提及）。⇒ **EI 是课外内容，答辩时要一句解释**。

## 2. Lecture 11 讲了什么（关键页）

| 主题 | 要点 |
|---|---|
| 物理代理的前提 | 除了贵的 fine model $f$，还有一个便宜的 **coarse model $c$** |
| **AMMO（Approximation & Model Management Optimization）** | 定义 **比例因子 $\beta(x)=f(x)/c(x)$**，用一阶 Taylor 展开得 $\beta_k$，代理 $s_k(x)=\beta_k(x)\,c(x)$ |
| **信任域管理** | $\rho_k=\dfrac{f(x^{(k)}+h)-f(x^{(k)})}{s_k(x^{(k)}+h)-s_k(x^{(k)})}$；$\rho<0.25\Rightarrow\lambda/2$，$\rho>0.75\Rightarrow\lambda\times3$（典型值 $\rho_{\rm decr}=0.25,m_{\rm decr}=2,\rho_{\rm incr}=0.75,m_{\rm incr}=3$） |
| RSM | 序贯实验：小区域 DOE → 一阶模型 → 最速下降 → 近最优处换二阶模型 |
| Space mapping | non-parametric / parametric 两种 |

## 3. 我们的方法怎么映射到这套框架

| 课程概念 | 我们的对应物 | 备注 |
|---|---|---|
| fine model $f$ | 闭环仿真给出的 $t_{90}$（$T=1.5$ s，核每步重解，$\approx1.4$ s/次） | 黑盒、无梯度 |
| **coarse physical model $c$** | **闭环谱** $\mu_{\max}$（一次 `eig`，$\approx$10 ms） | 详见下 |
| **比例因子 $\beta=f/c$** | 取 $c(\theta)=\ln10/\lvert\mu_{\max}(\theta)\rvert$，则 $\beta\approx1$ | 实测 $t_{90}$ 与 $\ln10/\lvert\mu\rvert$ 差 <10% ⇒ $\beta\in[1.0,1.12]$ |
| **model management（信任域）** | 保真度阶梯：谱 → 粗网格 → 全网格；只在代理与仿真不一致时下降档 | 与 AMMO 的 $\rho$ 判据同构 |
| hybrid surrogate | **谱 + Kriging 修正**（谱作 GP 的均值函数） | 正是 Lecture 10 的 *hybrid* 类 |
| functional surrogate | Kriging（$\log t_{90}$ 的 GP） | 用来做**全局**探索 |
| infill 判据 | 约束 EI（课外补充） | 课程未讲，需一句话解释 |

**一句话定位（可直接写进 slides / 报告）**

> 我们的方案 = **Lecture 11 的 AMMO 物理代理**（谱当 coarse model、$\beta\approx1$ 的比例修正 + 信任域式的保真度管理）
> **叠加 Lecture 10 的 Kriging** 做全局探索；EI 只是课外借来的 infill 判据。

## 4. 因此要做（或已经做）的三处措辞调整

1. **不要把方法说成"GP + EI"**，而要说成"**物理代理（谱）+ hybrid surrogate + 模型管理**"，GP/EI 是其中的全局搜索部件。
2. **"多保真"要强调第一档是物理模型而不是粗网格**——这是与班里组 4（多精度贝叶斯优化，数值精度档位）的差别。
3. **$\beta\approx1$ 是一个可以量化的卖点**：说明我们的 coarse model 已经非常准，代理的价值主要在于**排序/筛选**（哪些点值得花 1.4 s），而不是替代仿真给出数值。

## 5. 待验证（若要写进报告）

- [ ] $\beta(\theta)=t_{90}/\big(\ln10/\lvert\mu_{\max}\rvert\big)$ 在 $(b,k,\varphi)$ 上的**分布**（扫几十个点即可，谱 10 ms + 仿真 1.4 s ⇒ 约 1 分钟）
  —— 若 $\beta$ 稳定在 1.0–1.1，AMMO 的"一阶 $\beta$ 修正"就够用；若波动大，则必须用 Kriging 修正。
- [ ] 用 AMMO 的 $\rho$ 判据做一个"何时从谱降到仿真"的规则，看能否省下评估次数（与纯 EI 对比）。
