# CLI 参考

唯一入口：`python main.py <command> [options]`（在 `code/` 下运行）。
`python main.py --help` 列出全部命令；`python main.py <cmd> --help` 看具体参数。
子模块也可单独用 `python -m experiments.sweep ...` / `python -m viz.cli ...` 调用。

## 优化主流程（`opt/cli.py`）

| 命令 | 作用 |
|---|---|
| `flow` | 跑通全流程（单一方法）+ 高保真复核 + 收敛图；结果存 `data/flow-*.npz`，日志写 `logs/` |
| `verify b k phi` | 高保真复核给定 `(b,k,phi)` |
| `compare` | 多方法 × 多种子对比 |
| `sensitivity` | 相位公差窗口 + γ 敏感性（写 `data/sensitivity.json`） |
| `scan` | 多 a 档扫描 |

```bash
python main.py flow --a 20 --B 60 --seed 0          # 最终主流程（默认 top-12 + PI + polish）
python main.py flow --method surrogate_prior --acq ei --no-polish   # 复现早期 6+6 + EI
python main.py verify 12 1.0 3.14 --a 20
python main.py compare --methods surrogate_prior,lhs,random --seeds 0,1,2
python main.py sensitivity --a 20
python main.py scan --a-list 15,20,25,30 --B 60
```

`flow` 的 `--acq {ei,pi,exploit,ucb}` 与 `--polish/--no-polish` 默认取
`core/config.py` 的 `FINAL_ACQ` / `FINAL_POLISH`（最终流程）。

## 实验（写 `data/`）

| 命令 | 模块 | 作用 |
|---|---|---|
| `sweep` | `experiments/sweep.py` | 外参扫描（`--axis a|N|gamma`、`--values`、`--out`）→ `data/sweeps/<out>/` |
| `landscape` | `experiments/landscape.py` | 稠密谱网格 `f(b,k,phi)=t90` 的地形与局部极小 |
| `ablation` | `experiments/ablation.py` | 消融：φ 周期编码、EI 起点去重、约束 EI |
| `mf` | `experiments/mf_benchmark.py` | 多保真预算效率（F2 等效成本） |
| `beta` | `experiments/beta_stability.py` | β = t90 / (ln10/|μ|) 的分布 |
| `terrain` | `experiments/terrain_analysis.py` | 随机起点沿最速下降的吸引域统计 |
| `calibrate` | `experiments/calibrate_landscape.py` | 谱网格上抽样真仿真，量化偏差 |
| `verify-terrain` | `experiments/verify_terrain_truth.py` | 谱地形的盆地在真仿真里是否存在 |
| `archive` | `experiments/archive_compare.py` | 把 `compare-parallel.json` 归档成与 sweep 一致的 npz |
| `enrich` | `experiments/enrich_pool.py` | 给旧 sweep 存档补候选池字段（`X_pool` / `pool_t90`） |
| `parallel` | `experiments/run_parallel.py` | 并行 runner（先探测系统占用、≤50% 额度、单线程 BLAS） |
| `export-demo` | `experiments/export_demo.py` | 导出 `report/midterm2/demo/demo_data.json` |

```bash
python main.py sweep --axis a --values 5:45:1 --out a-scan --n-pool 1000
python main.py sweep --axis N --values 50,100,200 --out N-scan
python main.py sweep --axis gamma --values 0.1,0.3,1,3,10 --out gamma-scan
python main.py landscape --a 20 --N 60 --nb 41 --nk 31 --nphi 48
python main.py ablation / mf / beta / terrain / calibrate / verify-terrain
python main.py parallel --max-workers 12
python main.py enrich --scan a-scan --scan N-scan --scan gamma-scan
python main.py export-demo
```

## 出图 / 动画（`viz/cli.py`，读 `data/`，写 `figures/viz/`）

| 命令 | 说明 |
|---|---|
| `viz review` | 全部评审图（等价于依次跑 `tolerance|sweeps|cost|xt|calib|ak|polish|acq|localopt`） |
| `viz tolerance` | 相位公差（相对相位 + 不可行区上移） |
| `viz sweeps` | a / N / γ 三联扫描图（共用纵轴） |
| `viz cost` | 成本–精度帕累托 |
| `viz xt` | 均匀 vs 最优的 x–t 时空热图 |
| `viz calib` | β 校准对角线图 |
| `viz ak` | (a,k) 热图 + k*(a) / b*(a) |
| `viz polish` | polish 消融对比（no-polish vs polish，5 seeds） |
| `viz acq` / `viz localopt` | 约束 EI 消融 / 内层优化对比 |
| `viz landscape --tag a20` | 3D 地形静态图 |
| `viz landscape-anim --tags a5,...,a45` | a 扫描逐帧动画 |
| `viz sweep-anim --scan a-scan` | 外参扫描逐帧（每帧一次完整优化） |
| `viz t90-curve` | t90* 随外参变化曲线 |
| `viz replay --tag a20 [--gif]` | 60 步搜索过程回放（逐帧 PNG + mp4/gif） |
| `viz slices` / `basins` / `terrain` | k–φ 切片矩阵 / 流域图 |
| `viz iso --tag a20` / `iso-all` / `iso-export` | 3D 等值面静态图 / 导出 |
| `viz midterm-fig` | 中期 slides 用的图（历史） |
| `viz final-figs` | 最终 slides 的图 → `report/final/figs/`（`viz/final/make_final_figs.py`） |
| `viz final-anim` | P14 的 a 扫描动画（mp4 + gif + poster；`viz/final/make_p14_animation.py`） |
| `viz final-pptx` | 用 `report/final/pages300/slide-NN.png` 组装 22 页 PPTX，并在 P3/P14/P19 嵌入视频（`viz/final/assemble_pptx.py`） |

```bash
python main.py viz review
python main.py viz replay --tag a20 --gif
python main.py viz landscape --tag a20
python main.py viz sweep-anim --scan a-scan
python main.py viz slices
python main.py viz iso --tag a20
python main.py viz iso-export --tags a20,a25,a45 --out ../report/viz-kit/demo
python main.py viz final-figs
python main.py viz final-anim
python main.py viz final-pptx
```
