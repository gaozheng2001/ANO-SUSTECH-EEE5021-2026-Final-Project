# ReactorGainOpt — Python 代码（中文版）

*[English version → README.md](README.md)*

管式反应器**装填形状** $\lambda(x)$ 的代理辅助优化（控制器固定）。把
“候选池 → 物理粗模型 → 精筛 → 代理引导迭代”抽成一个框架 `opt()`；每个设计选择
（初始设计、代理模型、采集函数、内层优化器）都是可注入的策略对象，比较方法不动框架。

**最终主流程**（报告用的那一版，`core/config.py` 里是默认值）：
纯谱 top-12 初始设计 + PI 采集 + L-BFGS-B + 代理上 polish，在 1000 点 LHS 候选池上
做 60 次真仿真。

## 依赖

Python 3.10（在 3.10.19 上测试）。依赖固定写在 [`requirements.txt`](requirements.txt)：

| 包 | 版本 | 用途 |
|---|---|---|
| `numpy` | 2.2.6 | 核心物理与代理数学 |
| `scipy` | 1.15.3 | `scipy.stats.qmc`（LHS）、`scipy.optimize`（L-BFGS-B）、`scipy.linalg`（eig / 解线性系） |
| `scikit-learn` | 1.7.2 | 高斯过程回归（`GaussianProcessRegressor`）+ logistic 分类器 |
| `matplotlib` | 3.10.8 | `viz/` 的全部作图 |
| `numba` | 0.65.1 | `core/physics.py` 里的边界增益核求解（加速） |

```bash
python -m venv .venv && source .venv/bin/activate    # 可选
pip install -r requirements.txt
```

最终汇报资产用的可选包（见 `requirements.txt` 顶部注释）：
`python-pptx==1.0.2` —— PPTX 组装（`viz/final/assemble_pptx.py`）；
`imageio-ffmpeg==0.8.2` —— P14 动画的 H.264 编码（`viz/final/make_p14_animation.py`）。

## 快速开始

```bash
cd code
python main.py flow --a 20 --B 60 --seed 0    # 最终主流程，约 10 min → best t90 ≈ 0.085 s
python main.py --help                         # 全部命令
python main.py viz --help                     # 全部出图/动画命令
```

`flow` 会把日志写到 `logs/`、历史存档写到 `data/`、收敛图写到 `figures/`；
所有输出路径来自 `core/paths.py`。

## 复现报告里的结果

`data/`、`figures/`、`logs/` 都是运行产物（不入库），新 clone 出来是空的；给定 `--seed` 后
所有流程都是确定性的。从零重建：

```bash
cd code
pip install -r requirements.txt
python main.py flow --a 20 --B 60 --seed 0    # 最终主流程，一次运行（约 10 min）
python main.py sweep --axis a --values 5:45:1 --out a-scan --n-pool 1000   # 41 档 a
python main.py sweep --axis N --values 50,100,200 --out N-scan
python main.py sweep --axis gamma --values 0.1,0.3,1,3,10 --out gamma-scan
python main.py parallel --max-workers 12      # 多方法 × 多种子 benchmark
python main.py ablation && python main.py mf && python main.py beta
python main.py landscape --a 20 --N 60 --nb 41 --nk 31 --nphi 48
python main.py viz review                     # 报告用的评审图 → figures/viz/
python tests/verify_opt.py --quick            # 自检，约 1 min
```

全部命令与参数见 [docs/cli.md](docs/cli.md)。

## 最终汇报资产

最终 slide 的图、P14 的 $a$ 扫描动画和 PPTX 组装脚本都在 `viz/final/`（从
`report/final/` 移进来）：

```bash
cd code
python main.py viz final-figs    # slide 图 → report/final/figs/
python main.py viz final-anim    # fig_p14_animation.{mp4,gif} + poster
# 先把 report/final/final-slides.pdf 渲染成 report/final/pages300/slide-NN.png
python main.py viz final-pptx    # 22 页 PPTX，视频在 P3/P14/P19
```

`final-figs` 读 `data/` 的归档结果和中期 demo 帧；`final-anim` 还需要
`imageio-ffmpeg`；`final-pptx` 依赖 `python-pptx`，并把 demo、a-scan 动画和
搜索回放三段视频嵌进去（自动开始、循环、播放完毕返回开头）。各输出的对应关系见
`docs/figures.md`。

## 目录结构

```
code/
├── main.py          ← 唯一 CLI 入口（把子命令分发给下面的模块）
├── core/            ← 共享基础层：配置、物理仿真、谱先验、作图、路径
├── opt/             ← 优化框架 + 策略 + 基线 + runner + 主流程子命令
├── experiments/     ← 写 data/ 的实验脚本（扫描、地形、消融……）
├── viz/             ← 出图/动画脚本；viz/final/ 生成最终 slide 资产
├── tests/           ← 独立自检（核、PDE 求解器、优化不变量）
└── legacy/          ← 归档的 MATLAB 脚本与已废弃的 pptx 生成器（不运行）
```

## 文档

| 文档 | 内容 |
|---|---|
| [docs/architecture.md](docs/architecture.md) | 主流程、框架 `opt()`、策略注册表、关键固定设定 |
| [docs/cli.md](docs/cli.md) | 完整 CLI 参考（主命令 + `viz` 子命令） |
| [docs/figures.md](docs/figures.md) | `figures/viz/` 与 `report/final/figs/` 各产物是什么 |
| [docs/pitfalls.md](docs/pitfalls.md) | 已知坑（数值、sklearn GP、旧存档） |
| [../docs/](../docs/) | 项目研发/过程记录（问题定义、验证、数据与日志规范等） |

## 自检

```bash
cd code
python tests/verify_kernel.py      # 核/谱 vs MATLAB 参考（μ 差 < 1e-5）
python tests/verify_sim.py         # 闭环 t90/Umax/λ 与 MATLAB 逐例对拍
python tests/verify_cn_vs_cfl.py   # CN（隐式）vs CFL 显式：t90 差 0.02–0.05 %
python tests/verify_opt.py --quick # 单流程不变量（预算、无重复……），约 1 min
```

## 说明

- `data/`、`figures/`、`logs/` 都是**运行产物**（被 git 忽略），可由上面的命令重建。
  文件约定见 `../docs/数据与日志规范.md`。
- `core/config.py` 的默认值（`FINAL_METHOD / FINAL_ACQ / FINAL_POLISH`）就是最终主流程。
  消融/对比实验脚本会**显式**传 `acq="ei", polish=False`，以复现各自归档的数据。
