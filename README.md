# ReactorGainOpt — 管式反应器中空间变反应速率分布的代理辅助优化

> **定稿标题（上报用）**：管式反应器中的空间变反应速率分布的代理辅助优化
> *Surrogate-Assisted Optimization of Spatially Varying Reaction-Rate Profiles*
>
> 期末 Project（单人组，课程 ANO 2026 秋）。公开仓库：<https://github.com/gaozheng2001/ANO-SUSTECH-EEE5021-2026-Final-Project>。**本目录是独立 git 仓库**（主仓库 ANO 不追踪它，见文末「Git 工作流」）。

## 一句话

被控对象的局部反应速率沿轴向空间变化 $\lambda(x)=a+b\sin(2\pi kx+\varphi)$。
**总剂量 $\int_0^1\lambda\,dx=a$ 固定**时，分布的起伏幅度 $b$、周期数 $k$、相位 $\varphi$
会改变闭环的收敛时间 $t_{90}$。我们研究：**怎样安排 $\lambda(x)$ 的空间分布能让闭环最快收敛**，
并给出最优形状、均值扫描与 $(a,k)$ 地势图、相位公差窗口，以及代理辅助优化每一处设计选择的对照证据。

评估是黑盒闭环仿真（1 次 $\approx1.6$ s），用 **LHS + GP（以冻结谱为物理均值）+ 约束 EI/PI + 内层 L-BFGS-B + 代理 polish**，
并同预算对照 **SMF**（Lecture 12）、DE、PSO、随机、LHS。

## 关键结果（终期汇报口径）

| 结果 | 数值 |
|---|---|
| 最优 vs 均匀装填 | $t_{90}$ = **0.086 s** vs 0.245 s（**2.8×**）；$t=0.12$ s 时 3% vs 34% |
| 最终主流程 | 纯谱 top-12 初始 + PI 采集 + L-BFGS-B + 代理 polish，60 次真仿真 → **0.085 s** |
| 最优解结构 | $b^*=\min(a,50-a)$（贴 $\lambda_{\min}\to0$ 的边界），$k^*\approx1$，$\varphi^*\approx2.4$–$2.6$ |
| $a$-scan（41 档） | 0.183 s（$a{=}5$）→ **0.079 s**（$a{=}25/26$）→ 0.124 s（$a{=}45$） |
| 谱粗模型 | $\rho=0.998$（排序一致）、$\beta=1.049$（60 点，IQR [1.040,1.055]）、约 10 ms vs 1.6 s |
| 多保真 | 混合 F1+F2 在 **12.2** F2 等效成本到 0.086；全 F2 要 61 才 0.089 |
| 相位公差 | 窗口 **15.0°**（−14.5°/+0.5°，单侧），58% 相位可行；$\varphi^*=2.61$ |
| 最优盆地 | 只占可行盒约 **0.01–0.7%**（$a{=}20$ 时 0.02%）→ 必须用代理，不能盲搜 |
| 其他外参 | $N$ 全程只变 3.8%、$\gamma$ 不变 → 都可固定 |

## 目录

```
ReactorGainOpt/              ← 独立 git 仓库
├── README.md      ← 本文件（项目总览）
├── TODO.md        ← 任务清单与验收（各阶段完成情况）
├── docs/          ← 研发/过程记录：选题定稿、算法与流程、验证报告、方法对比、数据与日志规范…（索引：docs/README.md）
├── code/          ← Python 求解器 + 优化框架 + 实验 + 出图（core/ opt/ experiments/ viz/ tests/ legacy/）
├── data/          ← 实验数据（运行产物、不入库）
├── figures/       ← 结果图/动画（运行产物、不入库）
├── logs/          ← 运行日志（运行产物、不入库）
└── report/        ← 汇报交付物（本地保管，不随本仓库发布）
```

## 快速开始

```bash
cd code
pip install -r requirements.txt                # Python 3.10；版本固定的依赖清单
python main.py flow --a 20 --B 60 --seed 0     # 最终主流程（约 10 min）→ best t90 ≈ 0.085 s
python main.py viz review                      # 报告用的评审图（读 data/，写 figures/viz/）
python tests/verify_opt.py --quick             # 单流程自检（~1 min）
```

`python main.py --help` 看全部命令。文档入口：

- [`docs/README.md`](docs/README.md) — 研发过程记录索引 + 已定内容（问题、决策清单）
- [`code/README.md`](code/README.md)（中文：[`code/README.zh.md`](code/README.zh.md)）、[`code/docs/`](code/docs/) — 代码结构、CLI、图的清单、已知坑
- `report/` — 汇报材料（proposal / midterm / final 的 tex/pdf/pptx + 讲稿）；**含姓名/学号，本地保管，不随本仓库发布**

## 方法一句话

1. 黑盒：真闭环仿真（$\gamma>0$ 自适应），$\approx1.6$ s/次，无梯度。
2. 白盒粗模型：冻结自适应（$\gamma=0$）后闭环线性，一次 `eig` 得主特征值 $\mu$ → $t_{90}\approx\ln10/\lvert\mu\rvert$（$\approx10$ ms）。
3. 代理：GP on $\log t_{90}$，以谱预测为均值（GP 只拟合残差）。
4. 采集：约束 EI/PI（$\times$ logistic 可行概率），内层 L-BFGS-B，选点后在代理上 polish（SMF 式）。
5. 多保真（可选）：F1（$N{=}50$）上跑整条流程，top-5 用 F2 复核 → 12.2 F2 等效成本。

细节与每一步的对照数据见 `docs/算法与流程.md`、`docs/方法对比与选择证据.md` 与终期讲稿。

## 参考文献

- M. Krstic, A. Smyshlyaev, *Boundary Control of PDEs: A Course on Backstepping Designs*, SIAM, 2008（§13 自适应反步）。
- A. Smyshlyaev, M. Krstic, *Adaptive Control of Parabolic PDEs*, Princeton University Press, 2010。
- Y. Orlov, D. Dochain, "Discontinuous feedback stabilization of minimum-phase semilinear infinite-dimensional systems with application to chemical tubular reactor", *IEEE Trans. Automatic Control*, 2002.
- L. Bhan, Y. Shi, M. Krstic, "Adaptive control of reaction–diffusion PDEs via neural operator-approximated gain kernels", *Systems & Control Letters*, 2025.
- J. W. Bandler et al., "Space mapping: the state of the art", *IEEE Trans. Microwave Theory and Techniques*, 2004.
- A. J. Booker et al., "A rigorous framework for optimization of expensive functions by surrogates", *Structural Optimization*, 1999.
- D. R. Jones, M. Schonlau, W. J. Welch, "Efficient global optimization of expensive black-box functions", *J. Global Optimization*, 1998.
- C. E. Rasmussen, C. K. I. Williams, *Gaussian Processes for Machine Learning*, MIT Press, 2006.

完整 biblatex 条目见本地汇报材料 `report/proposal/refs.bib`（不随本仓库发布）；
课程讲义部分：ANO 课程第 9 周（DoE）与第 10–12 周（代理模型、代理优化）的讲义。

## Git 工作流

- 本目录是独立 git 仓库（主仓库 ANO 不追踪它，其 `.gitignore` 里是 `/Project/ReactorGainOpt/`）；公开仓库地址：<https://github.com/gaozheng2001/ANO-SUSTECH-EEE5021-2026-Final-Project>。
- **追踪**：`code/`（Python 实现）、`docs/`（研发过程记录）、`README.md`、`TODO.md`、`LICENSE`（MIT）。
  忽略：`report/`（汇报交付物，含姓名/学号，本地保管、不随仓库发布）、`figures/`、`data/`、`logs/` 的运行产物、
  LaTeX 中间件、`pages300/`（见 `.gitignore`）。
- **公开历史**：公开仓库从清理后的当前树建立单一初始 commit 发布，不包含早期开发历史（旧历史含本机路径与其他项目名）。
- **提交习惯**：后续按主题提交并推送到 `main`。

## License

[MIT](LICENSE)

## 运行约定

- Python 3.10（含 numpy / scipy / scikit-learn / matplotlib / numba）；MATLAB 版只在 `code/legacy/matlab/`（不运行，作交叉验证基准）。
- 长时实验放后台跑；结果 `data/`、`figures/`、`logs/` 均不入库、可重建。
- 图表 300 dpi；无显示器 → 一律导出 PNG 后 `view_image` 核对。
- 随机种子固定，数据与日志的命名/归档约定见 `docs/数据与日志规范.md`。
