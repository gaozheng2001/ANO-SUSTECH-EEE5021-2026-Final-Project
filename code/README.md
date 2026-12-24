# ReactorGainOpt — Python code

*[中文版 → README.zh.md](README.zh.md)*

Surrogate-assisted optimization of the **spatial catalyst loading profile** $\lambda(x)$
of a tubular reactor, with the boundary controller fixed. The optimization loop
“candidate pool → physical coarse model → screening → surrogate-guided iteration” is
wrapped in one framework `opt()`; every design choice (initial design, surrogate,
acquisition function, inner optimizer) is an injectable strategy object, so comparing
methods never touches the framework.

**Final pipeline** (the one used in the report, set as default in `core/config.py`):
pure-spectral top-12 initial design + PI acquisition + L-BFGS-B + surrogate polish,
60 true simulations on a 1000-point LHS pool.

## Requirements

Python 3.10 (tested with 3.10.19). All dependencies are pinned in
[`requirements.txt`](requirements.txt):

| Package | Version | Used by |
|---|---|---|
| `numpy` | 2.2.6 | core physics & surrogate math |
| `scipy` | 1.15.3 | `scipy.stats.qmc` (LHS), `scipy.optimize` (L-BFGS-B), `scipy.linalg` (eig / solve) |
| `scikit-learn` | 1.7.2 | Gaussian-process regression (`GaussianProcessRegressor`) + logistic classifier |
| `matplotlib` | 3.10.8 | all figures in `viz/` |
| `numba` | 0.65.1 | fast boundary-kernel solve in `core/physics.py` |

```bash
python -m venv .venv && source .venv/bin/activate    # optional
pip install -r requirements.txt
```

Optional for the final presentation assets (see the comment header in `requirements.txt`):
`python-pptx==1.0.2` — PPTX assembly (`viz/final/assemble_pptx.py`);
`imageio-ffmpeg==0.8.2` — H.264 encoding of the P14 animation (`viz/final/make_p14_animation.py`).

## Quick start

```bash
cd code
python main.py flow --a 20 --B 60 --seed 0    # final pipeline, ~10 min → best t90 ≈ 0.085 s
python main.py --help                         # all commands
python main.py viz --help                     # all figure/anim commands
```

`flow` writes a log to `logs/`, a history archive to `data/`, and a convergence
figure to `figures/`. All output paths come from `core/paths.py`.

## Reproducing the reported results

`data/`, `figures/` and `logs/` are git-ignored run products, so a fresh clone has no
data; everything is deterministic given `--seed`. Rebuild from scratch:

```bash
cd code
pip install -r requirements.txt
python main.py flow --a 20 --B 60 --seed 0    # final pipeline, 1 run (~10 min)
python main.py sweep --axis a --values 5:45:1 --out a-scan --n-pool 1000   # 41 a-values
python main.py sweep --axis N --values 50,100,200 --out N-scan
python main.py sweep --axis gamma --values 0.1,0.3,1,3,10 --out gamma-scan
python main.py parallel --max-workers 12      # multi-method × multi-seed benchmark
python main.py ablation && python main.py mf && python main.py beta
python main.py landscape --a 20 --N 60 --nb 41 --nk 31 --nphi 48
python main.py viz review                     # the report figures → figures/viz/
python tests/verify_opt.py --quick            # self-check, ~1 min
```

See [docs/cli.md](docs/cli.md) for all commands and their options.

## Final presentation assets

The slide-specific figures, the P14 $a$-scan animation and the PPTX assembly live
in `viz/final/` (moved out of `report/final/`):

```bash
cd code
python main.py viz final-figs    # slide figures → report/final/figs/
python main.py viz final-anim    # fig_p14_animation.{mp4,gif} + poster
# render report/final/final-slides.pdf → report/final/pages300/slide-NN.png first
python main.py viz final-pptx    # 22-page PPTX with videos on pages 3, 14, 19
```

`final-figs` reads the archived `data/` files and the midterm demo frame;
`final-anim` also needs `imageio-ffmpeg`; `final-pptx` needs `python-pptx` and
embeds the demo, a-scan animation and replay videos (auto-start, loop, rewind).
The three pages with videos are P3, P14 and P19.  `docs/figures.md` lists every
output and the matching command.

## Layout

```
code/
├── main.py          ← the only CLI entry point (dispatches to the modules below)
├── core/            ← shared layer: config, physics simulation, spectrum prior, plotting, paths
├── opt/             ← optimization framework + strategies + baselines + runner + CLI subcommands
├── experiments/     ← experiment scripts that write data/ (sweeps, landscape, ablation, …)
├── viz/             ← figure/animation scripts; viz/final/ builds the final-slide assets
├── tests/           ← standalone self-checks (kernel, PDE solver, optimization invariants)
└── legacy/          ← archived MATLAB scripts and an obsolete pptx generator (not run)
```

## Docs

| Document | Contents |
|---|---|
| [docs/architecture.md](docs/architecture.md) | main loop, framework `opt()`, strategy registry, fixed settings |
| [docs/cli.md](docs/cli.md) | full CLI reference (main commands + `viz` subcommands) |
| [docs/figures.md](docs/figures.md) | what each `figures/viz/` and `report/final/figs/` product is |
| [docs/pitfalls.md](docs/pitfalls.md) | known traps (numerics, sklearn GP, old archives) |
| [../docs/](../docs/) | project research/process notes (problem definition, validation, data conventions) |

## Tests (self-checks)

```bash
cd code
python tests/verify_kernel.py      # Python kernel/spectrum vs MATLAB reference (μ diff < 1e-5)
python tests/verify_sim.py         # closed-loop t90/Umax/λ diff vs MATLAB, case by case
python tests/verify_cn_vs_cfl.py   # Crank–Nicolson vs explicit CFL: t90 diff 0.02–0.05 %
python tests/verify_opt.py --quick # single-run invariants (budget, no duplicates, …), ~1 min
```

## Notes

- `data/`, `figures/` and `logs/` are **run products** (ignored by git); they are
  rebuilt by the commands above. See `../docs/数据与日志规范.md` for the file conventions.
- Defaults in `core/config.py` (`FINAL_METHOD / FINAL_ACQ / FINAL_POLISH`) are the
  final pipeline. Ablation/comparison experiment scripts pass `acq="ei", polish=False`
  explicitly to reproduce their archived data.
