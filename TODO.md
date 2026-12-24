# TODO — ReactorGainOpt 任务清单与验收标准

> 接力用法：每完成一项把 `[ ]` 改 `[x]`，并在该行末尾用 `→` 记下关键数字/结论（如 `→ γ*=0.42, γ*sim=3.1, 保守 7.4×`）。
> 设计与推导依据全部在 `docs/archive/选题调研.md`（下文用 §N 指向它）。**本文件不含个人信息，可随时合入主仓库。**

## 阶段 0 · 已完成

- [x] 选题调研：老师要求拆解、班级 17 组撞车分析、研究方向接口、四档降级阶梯、物理背景与定名、优化问题性质、决策变量/目标/约束（§1–§16）
- [x] 定稿标题：*Surrogate-Assisted Multi-Objective Gain Tuning for Adaptive Boundary Control of Tubular Reactors*（§14.1 档 ①；报告可用档 ②）
- [x] 目录与 git 约定（本目录独立仓库，主仓库不追踪）

## 阶段 1 · 三步验证（✅ 2026-11-10 全部通过，详见 `docs/阶段1-验证报告.md`）

**1.1 核求解器 vs Bessel 闭式**（`code/legacy/matlab/kernel_box.m` + `code/experiments/ref_kernel_python.py` + `code/legacy/matlab/main_check_kernel.m`）
- [x] 三角域箱式格式解 $\hat k_{xx}-\hat k_{yy}=\lambda\hat k,\ \hat k(x,0)=0,\ \hat k(x,x)=-\frac12\int_0^x\lambda$（`'box4'`：四点各取各自角点处的 λ，与参考实现 `controller_kernel_solver_box` 同格式；`'box1'` 保留对照）
- [x] 与闭式 $-\lambda_0y\,I_1(\sqrt{\lambda_0(x^2-y^2)})/\sqrt{\lambda_0(x^2-y^2)}$ 对比（$x\to y$ 处用极限 $I_1(s)/s\to1/2$）
- [x] 网格 $h,\ h/2,\ h/4$ 各跑一次，打印最大绝对误差与观测收敛阶
- **Done**：观测阶 $\ge 1.8$，最大相对误差 $<1\%$（$\lambda_0=25$，$N=100$）→ **阶 2.012/2.005/2.002；N=100 相对误差 1.03e-5、max|err| 5.66e-4；边界条件精确**
- [x] 附加交叉验证（`code/experiments/ref_kernel_python.py` + 参考实现）：空变 λ 下与 `controller_kernel_solver_box` 逐点差 **3.7e-13**（相对 1e-15）；空变 λ 的自收敛阶 **1.99/2.00**；`box4` 与 `box1` 在 λ 平缓时差 1.2e-3、T₉ 时差 1.4e-2

**1.2 闭环（$\lambda$ 已知）+ 谱对账**（`code/legacy/matlab/sim_closedloop.m` + `code/legacy/matlab/main_check_closedloop.m`）
- [x] 实现 plant 显式格式 $u_t=u_{xx}+\lambda(x)u$，$u(0)=0$、$u(1)=U(t)$，$U=\int_0^1k(1,y)u(y)dy$
- [x] 取 $\lambda\equiv\lambda_0>\pi^2$（开环发散）先验证不控制时确实发散
- [x] 加精确核控制，拟合 $\|u(t)\|$ 的衰减率，与目标系统谱（热方程部分 $\pi^2$）对比
- **Done**：实测衰减率与理论差 $<10\%$ → **−9.8632 vs −π²=−9.8696（0.07%）；开环 +15.1315 vs 15.1304；dt 减半只差 0.03%**

**1.3 自适应（$\lambda$ 未知）+ 扫 $\gamma$**（+ `code/legacy/matlab/main_gamma_scan.m`）
- [x] 实现更新律 $\dot{\hat\lambda}=\mathrm{Proj}\big(\gamma\frac{u}{1+\|\hat w\|^2}[\hat w-\int_x^1\hat k(y,x)\hat w\,dy],\hat\lambda\big)$ 与投影
- [x] 对数网格扫 $\gamma\in\{10^{-2},\dots,10^{2.5}\}$（13 点 × 3 个 $\hat\lambda_0$ 档），记录 $t_{90}$、$\max_t|U|$、$\|\hat\lambda-\lambda\|_\infty$、是否收敛
- [x] 对临界点用**减半 $dt$** 复核，判定是真失稳还是格式失稳
- **Done**：得到 $\gamma$–稳定/性能相图，且能指认临界 $\gamma^\star_{\rm sim}$ → **γ\*_sim = 104.4 / 7.37 / 63.6（三档 λ̂₀ 差 14 倍）；2γ\* 时三档 dt 结论相同 ⇒ 控制失稳，与 dt 无关**

**熔断判定**（11/24 前）：1.1–1.3 全部跑通 → **走 M 档**（保留多目标阶段）。

**阶段 1 的三条新结论（影响阶段 3/4 的实验设计）**
- [x] 解析界保守性已量化：论文口径 **γ\*=0（下溢）**；换真实核范数仍小 **7.7 个数量级**（按式 (113) 的 $e^{2\bar\lambda}$ 口径小 32 个数量级）→ Q1 成立、Q2 升为核心
- [x] 自适应律**不辨识参数**（λ̂ 在 u 衰减后冻结/漂移，方向不随误差符号翻转）→ 约束 ②（$\varepsilon_\lambda$）很可能大面积不可行，需改成“漂移预算”或降级为诊断量
- [x] 可行域是**双边锥形**（核过强也失稳），由 $\hat\lambda_0$ 形状主导 → 阶段 3 的可行性分类器有明确靶子

## 阶段 2 · Proposal（✅ 2026-11-24 交付，w12）

- [x] 一页纸 Proposal：`../report/proposal/tex-en/proposal-en.pdf`（1 页）+ `tex-zh/proposal-zh.pdf`（1 页），共享 `refs.bib`（8 条，实引 8 条）
- [x] 12 页 beamer PPT：`../report/proposal/ppt/proposal-slides.pdf`（0 Overfull），配色沿用课程模板
- [x] 讲稿 + 19 条模拟 QA：`../report/proposal/ppt/讲稿与QA.md`（目标 5 分钟，每页给秒数）
- [x] 两轮外部评审（网页版 Gemini，材料在 `ppt/review-kit/`）并逐条落地
- [x] 代码侧修正（评审揪出）：新增 `lam_profile.m` 做**零均值重偏置**，使 $\int\lambda\,dx=a$ 对非整数 $k$ 也成立；相位范围由 $\pi/k$ 更正为 $[0,2\pi)$
- [ ] 周五（11/26）课堂抽查讲解 —— 按讲稿节奏演练，重点准备 Q1（为什么不把分布告诉控制器）与 Q0（方法属于课程哪类代理）

## 阶段 3 · 代理框架（✅ 已完成，改为 Python 实现）

> 原计划写 MATLAB 函数（`lhs_design.m` / `spectrum_prior.m` / …），实际改为 **Python 单文件模块**，
> 每块都是可替换的策略对象（见 `docs/算法与流程.md` §2、§6）。

- [x] 候选池 LHS + 谱筛 + maximin → `strategies.LHSFilteredDesign`
- [x] 谱粗模型 `log(ln10/|μ|)` → `physics.ReactorProblem.prior_fn`（numba 核求解）
- [x] GP 回归（残差 + 谱均值）→ `strategies.GPResidual`
- [x] 可行性分类（右删失）→ `framework.opt` 里的 LogisticRegression
- [x] 约束 EI → `strategies.ei_constrained`（EI × p_valid）
- [x] 采集函数连续最大化 → `strategies.propose_local`（池前 5 起点 + L-BFGS-B）
- [x] 基线：`lhs` / `random` / `de`（`baselines.py`）；RBF / 多项式 / 零拟合（`strategies.py`）
- [x] 单流程回归自检 → `tests/verify_opt.py`（--quick 约 1 min）

## 阶段 4 · 主实验（✅ 已完成）

- [x] 实验 A：$a$ 扫描（41 档，`sweep.py --axis a`，存档在 `data/sweeps/a-scan/`）
- [x] 实验 B：$N$ 扫描（50/100/200）与 $\gamma$ 扫描（0.1–10）
- [x] 实验 D：等预算 $B=60$ 下 **代理 vs 无先验 GP vs 零拟合 vs RBF vs DE**（5 种子，见 `docs/算法与流程.md` §7）
- [x] 实验 C：**相位公差窗口**（窗口 2.356–2.618 rad = 15.0°，可行相位 58%，见 `docs/相位公差与β稳定性.md`）
- [x] 实验 E：$\beta$ 稳定性扩充（60 点：中位 1.049、IQR [1.040,1.055]、范围 [0.951,1.401]）
- [x] 最优解用验证档（$N=200$）复算（见 `docs/复核与修正-12-05.md`）
- [x] 景观诊断（$f$ 的局部极小、最优盆地 0.02% @ a=20，`landscape.py` + `figures/viz/fig_landscape-a20.png`）
- [x] 外参扫描动画与存档（`main.py viz sweep-anim` / `viz t90-curve`）

## 阶段 5 · 交付（12/22 – 12/28）

- [x] Final PPT（10 min）→ `../report/final/final-slides.pdf`（22 页，英文）+ `讲稿.md` + `PPT_CODE_MAP.md`
- [ ] IEEEtran 报告（双栏 4–6 页）
- [ ] 脱敏检查 + 合入路径（见 README「Git 工作流」）

## 阶段 6 · 复核与加固（✅ 12-05）

- [x] 子代理独立审查（`capfree-review`）：发现 B1（先验冻结）/B2（λmin 约束未实现）/B3/B4/B5
- [x] 修 B1：`propose_local` 实时先验 + 传约束 + 与池上 EI 兜底
- [x] 修 B2：λmin<0 判物理不可行（`lam_nonneg` 开关）
- [x] 修 B3：fallback 不重复评估（`tried` 集合）
- [x] 修 B4：`run_parallel` 补 `lamhat0=a`、`n_pool` 统一 1000
- [x] 单流程加固：φ 周期编码（`phi_circular`）、起点去重（`dedup_starts`）、trace 诊断
- [x] 消融：φ 编码与起点去重在 a=20 下**无测差异**（`docs/消融-改进项有效性.md`）
- [x] 文档整理：三份流程文档合并为 `docs/算法与流程.md`；过时文档归档到 `docs/archive/`

## 下一步（按收益排序）

- [x] 多保真预算效率（S5）：全 F2 61 / 全 F1 8.2 / 混合 12.2 / 纯谱 1.0（F2 等效），
      混合保真 median 0.0860 最好，见 `docs/多保真预算效率.md`
- [x] 约束 EI vs 无约束（S3）：**逐位相同**（a=20 时分类器未启用）
- [x] 实验 C（相位窗口 15°）、实验 E（β 60 点）
- [x] 补 SMF/PSO 基线：SMF 0.0850（最好）、PSO 0.1230；初始设计纯谱 top-12 0.0870 优于 6+6 的 0.0890
- [x] 优化器对照：L-BFGS-B 0.0890 vs 池上 argmax 0.0960（连续优化值 7%）
- [x] 三张图（tolerance / beta / landscape-ak）与 T=4 验证（0.0848 / 0.0790，与 T=2 一致）
- [x] 约束 EI 在 a=30 复测：仍与无约束逐位相同（`data/constrained-a30.json` vs `unconstrained-a30.json`）
- [x] 加 SMF 式 polish 后到 0.0850（并列 SMF）；最终主流程 = 纯谱 top-12 + PI + polish
- [ ] 若要提高多保真命中率：改善 F1 的**排序**（按不确定性挑候选，而非按 F1 均值）

## 早期开放问题（均已定案，保留作决策依据）

> **1、2、4 属旧选题（增益整定）范畴，已随选题改版作废**；3、5 的结论仍有效。
> 现行设定请看 `docs/选题定稿.md`（约束只有 $\int\lambda=a$ + 盒子约束，无 $U_{\max}$、无 $\varepsilon_\lambda$）。

1. $U_{\max}$（执行器限幅）取多少？建议先按"不控制时最大瞬时通量的 2–3 倍"定，并在报告里说明。
   → **阶段 1 实测参考**：精确核闭环 $\max_t|U|=1.33$（λ≡25，初值兼容化后）；三档 γ 扫描里 $\max_t|U|=1.40$（档 1/3）、$1.17$（档 2，控制偏弱），失稳档可达 8–12。
   → **改为“可达边界”视角**（§9.3）：不再问“取多少”，而是把 $U_{\max}\in\{1,2,5,10\}$ 当**外生预算**，标定 $T_{\min}(U_{\max})$ 与 $\mathcal R(U_{\max})$ —— 这条曲线本身就是结论 ①②。
2. $\varepsilon_\lambda$（估计收敛阈值）取 $\|\lambda\|_\infty$ 的 5%？
   → **建议放弃该约束的原始形式**：阶段 1 实测表明估计器不辨识参数（λ̂ 冻结/漂移），$\varepsilon_\lambda=5\%\|\lambda\|_\infty=1.4$ 在多数可行点上不可达；改为"$\|\hat\lambda(\cdot,T)-\hat\lambda_0\|_\infty\le$ 漂移预算"（诊断核失配程度），或直接降级为目标/诊断量。
3. $\lambda$ 情景族：5 个真值怎么选？建议覆盖 $\lambda<\pi^2$（自稳）、$\lambda\approx\pi^2$（临界）、$\lambda\gg\pi^2$（强不稳定）三档。
   → **阶段 1 已定主算例**：$\lambda(x)=20+8\cos\pi x\in[12,28]$（全 > π²，平滑、与"催化剂活性沿轴向缓变"吻合）。情景族建议 $\{20\pm8\cos\pi x,\;25,\;20+12\cos(2\pi x),\;\text{论文 T}_9\}$；论文 T₉（$\lambda\in[0,50]$）实测**无稳定窗口**，只作"困难情景"对照。
4. $l,\bar k$ 的数值估计方法：$\|I-\mathbb K\|$ / $\|I+\mathbb L\|$ 的离散估计（Q2 的核心，可能占 1–2 天）。
   → **阶段 1 已给出第一版**（`main_gamma_scan.m` 内 `kernel_inverse`）：逆核用三角积分方程 $l=k+\int_y^x k(x,\xi)l(\xi,y)d\xi$ 离散成下三角系统求解；得 $\|k\|_\infty=31.36$、$\|l\|_\infty=9.52$（λ̄=28），$\gamma^*_{\rm num}=2.16\times10^{-6}$，仍比实测 $\gamma^\star_{\rm sim}=104.4$ 小 7.7 个数量级 → Q2 需要**新的界的形式**（而非只换范数）。
5. 是否引入 $k$ 的截断阶作为第 5 个决策变量（只在做 $Q4$ 时才需要）。
   → 暂缓。阶段 1 的 5.3 条发现（精确核 + 剧烈 λ̂ 变化会过冲失稳）提示：更值得做的是"核平滑/低通强度"这一维，可作 $Q4$ 的轻量替代。

## 已知坑（踩之前先看）

- **区分两类失稳**：显式格式要求 $dt\lesssim h^2/2$；$\gamma$ 大时的失稳可能纯粹来自格式。临界点必须减半 $dt$ 复核。
  → 阶段 1 用 Crank–Nicolson（无格式稳定限制），实测 $\gamma=2\gamma^\star_{\rm sim}$ 时三档 $dt$（1e-3/5e-4/2.5e-4）的 $\|u(T)\|$ 完全相同 ⇒ **失稳来自控制回路**。但注意临界点附近是"收敛极慢"而非"突然发散"，$t_{90}$ 判据对 $T$ 敏感。
- **核每步重解**：$\hat k$ 依赖 $\hat\lambda(x,t)$（每步变），不能缓存核本身；能缓存的是"$\theta\to$ 整条轨迹指标"。
  → 实测开销：N=100 时 `kernel_box` 约 0.3 ms，1.5 s/dt=1e-3 的单条闭环约 1.4 s 机时；多保真可用 `updateEvery>1`。
- **Bessel 在 $x\to y$ 的极限**：$I_1(s)/s\to1/2$，直接算会 0/0。
- **离散核的查询必须落在格点上**：`interp2` 在 $x=1$ 的跨界单元会掺入域外 0 值，导致相对误差卡在 69% 且不收敛（而 $k(1,y)$ 恰好精确，容易误判）。令 plant 网格与核网格同间距即可零插值。
- **初值要与边界条件兼容**：$u_0=\sin\pi x$ 时 $U(0)=-1.33$，会造出人为冲击（$\|u\|$ 冲到 2.4，$t_{90}$ 0.233→0.334）。需要纯谱对账时用 `compatU`（令 $u_0\mathrel{+}=c x$，$c=U(u_0^{\rm base})/(1-U(x))$）。
- **发散判据**：$\max|u|>10^{8}$ 或出现 NaN 即判发散（等价于 float64 溢出前兆）；同时要求 $\hat\lambda$ 未顶到投影界（顶到也算"不可用"）。
- **报告图表**：`legend(ax,handles,labels)` 非法；`plot` 前先 `hold on`；`semilogy` 在 R2023a 不设轴属性（要 `set(ax,'YScale','log')`）；$t_{90}$ 这类窄跨度量不要用 log 轴。
