# 图与动画产物（`figures/`）

所有图都是**运行产物**（`figures/` 被 `.gitignore` 忽略），可由下面的命令重建。
`viz/style.py` 统一把输出写到 `figures/viz/`（`OUT_DIR = FIGURES_DIR / "viz"`），
300 dpi、统一配色。

## 1. `figures/viz/`（`main.py viz …` 的输出；终期报告用的图）

| 文件 | 命令 | 内容 |
|---|---|---|
| `fig_tolerance_relphase.png` | `viz tolerance` | 相位公差：相对相位 Δφ、不可行点移到顶部、15° 窗口 |
| `fig_sweeps_unified.png` | `viz sweeps` | a / N / γ 三联扫描图，共用纵轴 + ±5% 带（N 全程 3.8%、γ 不变） |
| `fig_cost_accuracy.png` | `viz cost` | 成本–精度帕累托（多保真 5 策略 + 6 基线，5 种子范围） |
| `fig_xt_uniform_vs_optimal.png` | `viz xt` | 均匀 vs 最优装填的 x–t 浓度偏差幅值 + λ(x) 轮廓 |
| `fig_calibration.png` | `viz calib` | 谱预测 vs 真值双对数校准（ρ=0.998、β=1.048、离群点注释） |
| `fig_landscape_ak.png` | `viz ak` | (a,k) 地势 + k*(a) 轨迹 + b*(a) 贴约束上界的 inset |
| `fig_polish.png` | `viz polish` | polish 消融对比（no-polish vs polish，5 seeds） |
| `fig_acq_constraint.png` | `viz acq` | 约束 EI vs 无约束 EI（a=20 / a=30 逐位相同） |
| `fig_localopt.png` | `viz localopt` | pool argmax vs L-BFGS-B |
| `fig_slices_kphi.png` | `viz slices` | 9 档 a 的 k–φ 切片矩阵（min over b），星号 = 每档最优 |
| `fig_terrain_basins.png` | `viz basins` | a=20 的 2000 起点流域（b–k 投影）+ 盆地产出占比 |
| `fig_iso_a20.png` | `viz iso --tag a20` | 3D 嵌套等值面静态图（单周期 φ） |
| `replay_a20/` | `viz replay --tag a20 --gif` | 搜索回放逐帧 PNG（84 帧）+ mp4/gif |
| `sweep-t90-curves.png` | `viz t90-curve` | t90* 随外参变化曲线 |
| `fig_landscape-a20.png` | `viz landscape --tag a20` | 3D 参数-性能点云 |
| `landscape_anim/` | `viz landscape-anim --tags …` | a 扫描的逐帧动画 PNG |
| `sweep_anim_a-scan/` | `viz sweep-anim --scan a-scan` | 外参扫描逐帧（每帧一次完整优化） |

> `viz review` 等于依次出 `tolerance / sweeps / cost / xt / calib / ak / polish / acq / localopt` 九张图。

## 2. `figures/` 顶层（其它命令 / 早期产物）

| 文件 | 来源 | 说明 |
|---|---|---|
| `fig_flow.png` | `main.py flow` | 单流程收敛图（最优 λ(x) + best-so-far） |
| `fig_compare-a20.png` | `main.py compare` | 多方法对比 |
| `fig_beta.png` | `main.py beta` | β 分布 |
| `fig_kernel_check.png` | `tests/verify_kernel.py`（早期） | 核 / 谱与 MATLAB 对拍 |
| `fig_landscape-a20.png`、`fig_landscape_ak.png`、`fig_tolerance.png` | 早期 landscape / tolerance 出图 | 已被 `figures/viz/` 的新版取代，保留可删 |
| `landscape-a.mp4/.gif`、`landscape_anim/` | 早期 a-scan 动画 | 同上 |
| `sweep-a.mp4/.gif`、`sweep-N-scan.mp4`、`sweep-gamma-scan.mp4`、`sweep_anim_*/` | `viz sweep-anim` 的早期输出 | 同上 |
| `sweep-t90-curves.png` | `viz t90-curve` | t90* 曲线 |

## 3. `report/final/figs/`（最终 slides 专用；`viz final-figs` / `viz final-anim`）

这些图由 `code/viz/final/` 生成，尺寸/字号按最终 slides 的整页显示调过；
数据入口仍是 `data/` 的归档结果。`report/` 不入库，所以产物留在本地交付目录。

| 文件 | 命令 | 用于 |
|---|---|---|
| `fig_p2_reactor.png` | `viz final-figs` | P2：裁自 `report/midterm2/assets/demo_frame_t050.png` 的两条粒子管 + 真实衰减曲线 |
| `fig_choice1_doe.png` | 同上 | P8：四种初始设计的 5-seed 中位/种子点 |
| `fig_choice2_surrogate.png` | 同上 | P9：四种代理的 5-seed 范围 |
| `fig_choice34.png` | 同上 | P10：左 EI/PI/exploit；右 pool argmax vs L-BFGS-B |
| `fig_choice5_cost.png` | 同上 | P11：F1/F2 成本-精度 |
| `fig_choice6_polish.png` | 同上 | P12：SMF 式 polish 前后 |
| `fig_p7_calibration.png` | 同上 | P7：谱预测 vs 真 t90 校准 |
| `fig_p14_animation_poster.png` | `viz final-anim` | P14 poster（a=25） |
| `fig_p14_animation.mp4/.gif` | `viz final-anim` | P14：a=5→45，左 a–t90、右 λ(x)，3.67 s |
| `fig_p17_basins.png` | `viz final-figs` | P17：2000 随机起点的盆地占比 |
| `fig_p18_tolerance.png` | `viz final-figs` | P18：24 点（15° 网格）相位扫描 |

`viz final-pptx` 不重新画图：它把 `report/final/pages300/slide-NN.png` 组装成
`report/final/final-slides.pptx`，并在第 3、14、19 页分别嵌入
`midterm2/demo/demo.mp4`、`report/final/figs/fig_p14_animation.mp4` 和
`figures/viz/replay_a20/replay_a20.mp4`（自动开始、循环、播放完毕返回开头）。
