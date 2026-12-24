# 架构与主流程

`code/` 按功能分层：`core`（物理与基础层）→ `opt`（优化框架与策略）→
`experiments`（写 `data/` 的实验脚本）→ `viz`（读 `data/` 出图）。`main.py`
是唯一 CLI 入口，只负责把子命令分发给各模块自己的 `main(argv)`。

## 1. 一次优化运行

```
python main.py flow --a 20 --B 60 --seed 0
   └─ core.config：ProblemConfig(a, λ̂0, γ, N, T, M) + OptConfig(B, n_init, n_pool, seed)
        └─ core.physics.make_problem → ReactorProblem
             ├─ evaluator(X)  真仿真 t90（γ>0，开自适应；Inf = 右删失/发散）     ~1.6 s/次
             └─ prior_fn(X)   冻结谱 log(ln10/|μ|)（γ=0；NaN = 谱不稳定）         ~13 ms/次
                  └─ opt.framework.opt(cfg, prob, evaluator, prior_fn, design, surrogate, acq_fn)
                       ① 候选池      design.pool(cfg, prob, rng)                （LHS，n_pool 点）
                       ② 粗模型      prior_fn(X_pool)                          （谱，~10 ms/点）
                       ③ 精筛        design.select(...) → 前 n_init 点做真仿真
                       ④ 迭代        surrogate.fit → acq_fn(ei_constrained) → propose_local
                                     （池上 EI 前 5 起点 → L-BFGS-B）→ （可选 polish）→ 真仿真
                       返回 OptResult(best_x, best_f, X, F, best_so_far, trace)
```

预算统一按**真仿真次数** `B` 计数（`n_eval`）；初始 12 点 + 迭代 48 步 = 60。

## 2. 最终主流程（默认配置）

`core/config.py` 里三个常量就是报告里的最终流程：

```python
FINAL_METHOD = "surrogate_prior_top"   # 纯谱 top-12 初始设计
FINAL_ACQ    = "pi"                    # PI 采集（与 EI 同族的 ei_constrained(…, acq="pi")）
FINAL_POLISH = True                    # 代理上再跑 pattern_polish（SMF 式）
```

- `OptConfig` 的默认 `acq` / `polish` 取上面两个常量，`main.py flow` / `sweep` 等
  不传参数时就是最终流程；
- 消融 / 对比脚本（`experiments/ablation.py`、`mf_benchmark.py`、`run_parallel.py`、
  `tests/verify_opt.py`）**显式传** `acq="ei", polish=False`，以此复现归档数据
  （归档时默认还是 EI + 无 polish）。
- 想复现早期的 6+6 + EI 配置：`python main.py flow --method surrogate_prior --acq ei --no-polish`。

## 3. 关键固定设定

| 项 | 取值 | 说明 |
|---|---|---|
| 决策变量 | $(b,k,\varphi)\in[0,\min(a,A-a)]\times[1,4]\times[0,2\pi)$ | $b$ 的上界由 $\lambda_{\min}\ge0$ 与 $\lambda_{\max}\le A$ 决定（$A=50$） |
| 控制器先验 $\hat\lambda_0$ | $=a$（只知均值） | $\hat\lambda_0{=}0$ 会死锁 |
| 自适应增益 $\gamma$ | 1（固定） | 实测 $t_{90}$ 对 $\gamma$ 不敏感（0.5–5 仅 2%） |
| 空间/时间 | $N{=}100$, $M{=}2000$, $T{=}2$ | $dt/h^2{=}10$，与 $M{=}4000$ 差 <0.01% |
| 判据 | $\lVert u\rVert_{L^2}\le0.1\lVert u_0\rVert$ | 未达标记 $t_{90}=\infty$ |
| 预算 | `B=60`，`n_init=12`，`n_pool=1000` | 池 = LHS 1000 点 |

## 4. 方法注册表（`opt/runner.py: make_method`）

| 方法名 | 初始设计 | 代理 | 说明 |
|---|---|---|---|
| `surrogate_prior` | `LHSFilteredDesign`（6 谱最优 + 6 maximin） | `GPResidual(use_prior=True)` | 早期“6+6”配置 |
| `surrogate_prior_top` | `PriorTopDesign`（纯谱 top-12） | `GPResidual(use_prior=True)` | **最终流程的初始设计** |
| `surrogate_noprior` | `LHSFilteredDesign` | `GPResidual(use_prior=False)` | 消融：去掉物理均值 |
| `surrogate_lhs_only` | `LHSDesign`（纯 LHS） | `GPResidual(use_prior=True)` | 消融：去掉谱筛选 |
| `surrogate_rbf` | `LHSFilteredDesign` | `RBFResidual(use_prior=True)` | 消融：RBF 代理 |
| `rbf_noprior` | `LHSFilteredDesign` | `RBFResidual(use_prior=False)` | 消融：RBF + 常数均值 |
| `surrogate_poly` | `LHSFilteredDesign` | `PolySurrogate()` | 消融：多项式代理 |
| `prior_only` | `LHSFilteredDesign` | `PriorOnly()` | 消融：不拟合，纯谱排序 |

另有 5 个无模型/经典基线（`opt/baselines.py: BASELINES`）：`lhs`、`random`、`de`、
`pso`、`smf`。它们走 `baselines.run_*`，不用 `opt()` 框架。

**新增方法**：在 `opt/strategies.py` 写一个类（实现 `pool`/`select` 或 `fit`/`predict`），
再在 `opt/runner.py` 的 `table` 里加一行；`framework.opt()` 与 `main.py` 都不用动。
采集函数在 `opt/strategies.py: ei_constrained`（`acq` 可选 `ei` / `pi` / `exploit` / `ucb`）。

## 5. 模块职责速查

| 文件 | 职责 |
|---|---|
| `core/config.py` | `ProblemConfig` / `OptConfig` / `Paths`；`FINAL_*` 常量 |
| `core/physics.py` | λ(x) → 反步核（numba）→ 闭环仿真 → 冻结谱 → `sim_t90` / `ReactorProblem` |
| `core/io_utils.py` | `data/` `figures/` `logs/` 落盘（Tee 双写） |
| `core/plotting.py` | `flow` 命令内嵌的收敛图与对比图（与 `viz/` 的评审图分开） |
| `opt/framework.py` | `opt()`：预算计数、可行分类、历史记录 |
| `opt/strategies.py` | 初始设计类、`GPResidual` / `RBFResidual` / `PolySurrogate` / `PriorOnly`、`ei_constrained`、`propose_local`、`pattern_polish` |
| `opt/sensitivity.py` | 相位公差窗口 / γ 敏感性（`main.py sensitivity`） |
| `opt/runner.py` | 方法注册表 + 多种子 + 结果保存 |
| `experiments/*.py` | 每个脚本一个实验，写 `data/`（`sweep` / `landscape` / `ablation` / `mf_benchmark` / `beta_stability` / `terrain_analysis` / `calibrate_landscape` / `verify_terrain_truth` / `archive_compare` / `run_parallel` / `export_demo` / `enrich_pool` / `ref_kernel_python`） |
| `viz/*.py` | 每个模块一族图（`review` / `replay` / `landscape` / `sweep_anim` / `curves` / `terrain` / `iso3d` / `midterm`），统一 `style.py` |
