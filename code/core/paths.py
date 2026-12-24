"""项目路径常量（唯一的路径来源）。

所有模块都从这里取 `data/`、`figures/`、`logs/` 的位置，不再各自用
`os.path.dirname(__file__)` 推算——模块移动时只改这一处。
"""
import os
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parents[1]        # code/
PROJECT_ROOT = CODE_DIR.parent                        # ReactorGainOpt/
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "figures"
LOGS_DIR = PROJECT_ROOT / "logs"
REPORT_DIR = PROJECT_ROOT / "report"
FINAL_DIR = REPORT_DIR / "final"
FINAL_FIG_DIR = FINAL_DIR / "figs"
MPLCACHE_DIR = CODE_DIR / ".mplcache"
MPLCONFIG_DIR = MPLCACHE_DIR

# matplotlib 默认会在 ~/.config 建缓存；这里统一指到 code/.mplcache，避免依赖用户目录的可写性
os.environ.setdefault("MPLCONFIGDIR", str(MPLCACHE_DIR))


def ensure_dirs():
    """创建 data / figures / logs（已存在则跳过）。"""
    for d in (DATA_DIR, FIGURES_DIR, LOGS_DIR):
        d.mkdir(parents=True, exist_ok=True)
