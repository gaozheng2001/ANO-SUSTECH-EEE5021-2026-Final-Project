# 已知坑（代码层面）

- **`for x in matrix` 在 numpy/MATLAB 都按列/行迭代**，配置矩阵时要用显式索引。
- `fitrgp` 的 `Sigma` ≠ sklearn 的 `alpha`（前者是标准差、后者是方差）；确定性仿真取 `alpha=1e-10`。
- sklearn 的 GPR **不支持自定义均值函数**，所以物理均值走“**去趋势**”：训练 $y-m(x)$，
  预测时再加回 $m(x)$（见 `opt/strategies.py: GPResidual`）。
- 谱在 $k{=}0.75$ 与 $k{=}1$ 处**排序会反转**，所以 6+6 初始设计只用一半预算按谱排序、
  另一半以 maximin 保分散；最终主流程改用纯谱 top-12（见 `docs/architecture.md` §2）。
- 因子 $\beta$ 的标定必须在**同一 $\hat\lambda_0$** 下做（核随 $\hat\lambda_0$ 变，谱与真值同时变）。
- 旧扫描存档（`a-scan`）**没有候选池字段**；回放会自动退化为只画初始设计点，
  要补池先跑 `main.py enrich --scan a-scan`。
- `surrogate_prior_top` / `surrogate_rbf` 等方法在 `opt/runner.py` 的 `table` 里注册；
  如果报 “未知方法”，检查 `name` 是否拼对（错误信息会列出全部可用名）。
- 运行时长：一次 `flow`（B=60、N=100）约 7–10 min；`sweep` 41 档用 8 worker 约 1.5 h。
  长时间实验用后台跑，别在前台等。
- 并发实验（`main.py parallel` / `sweep.py`）会先探测系统占用并按 ≤50% 额度选 worker 数；
  每个子进程强制 `OMP_NUM_THREADS=1`（避免 BLAS 线程超订）。
