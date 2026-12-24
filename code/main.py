#!/usr/bin/env python3
"""ReactorGainOpt 统一入口。

所有子命令都只是"分发"到 `core/`、`opt/`、`experiments/`、`viz/` 里的模块，
参数解析仍在各模块自己的 `main(argv)` 里，所以加新命令不用改这个文件的结构。

用法（在 code/ 下）：
    python main.py --help
    python main.py flow --a 20 --B 60 --seed 0
    python main.py sweep --axis a --values 5:45:1 --out a-scan
    python main.py viz review            # 生成 figures/viz/ 下的评审图
    python main.py viz landscape --tag a20
    python main.py viz replay --tag a20 --gif
"""
import importlib
import os
import sys

from core.paths import MPLCONFIG_DIR

os.environ.setdefault("MPLCONFIGDIR", str(MPLCONFIG_DIR))

# 命令 → (模块, 是否把子命令名一起传入)
COMMANDS = {
    # 优化主流程（opt/cli.py 自带 argparse 子解析器）
    "flow":        ("opt.cli", "sub"),
    "verify":      ("opt.cli", "sub"),
    "compare":     ("opt.cli", "sub"),
    "sensitivity": ("opt.cli", "sub"),
    "scan":        ("opt.cli", "sub"),
    # 实验（写 data/）
    "sweep":         ("experiments.sweep", ""),
    "landscape":     ("experiments.landscape", ""),
    "ablation":      ("experiments.ablation", ""),
    "mf":            ("experiments.mf_benchmark", ""),
    "beta":          ("experiments.beta_stability", ""),
    "terrain":       ("experiments.terrain_analysis", ""),
    "calibrate":     ("experiments.calibrate_landscape", ""),
    "verify-terrain": ("experiments.verify_terrain_truth", ""),
    "archive":       ("experiments.archive_compare", ""),
    "enrich":        ("experiments.enrich_pool", ""),
    "parallel":      ("experiments.run_parallel", ""),
    "export-demo":   ("experiments.export_demo", ""),
    # 出图 / 动画（读写 data/，写 figures/）
    "viz":         ("viz.cli", ""),
}

GROUPS = [
    ("优化主流程", ["flow", "verify", "compare", "sensitivity", "scan"]),
    ("实验（写 data/）", ["sweep", "landscape", "ablation", "mf", "beta", "terrain",
                    "calibrate", "verify-terrain", "archive", "enrich", "parallel", "export-demo"]),
    ("出图 / 动画（写 figures/）", ["viz"]),
]

HELP = """ReactorGainOpt — 装填形状的代理辅助优化

    python main.py <command> [options]

命令组（`python main.py <cmd> --help` 看具体参数）：
"""


def _print_help():
    print(HELP)
    for title, cmds in GROUPS:
        print(f"  [{title}]")
        for c in cmds:
            print(f"    {c}")
        print()
    print("示例：")
    print("    python main.py flow --a 20 --B 60 --seed 0")
    print("    python main.py sweep --axis a --values 5:45:1 --out a-scan")
    print("    python main.py viz --help")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help", "help"):
        _print_help()
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd not in COMMANDS:
        print(f"未知命令：{cmd}\n", file=sys.stderr)
        _print_help()
        return 2
    module, kind = COMMANDS[cmd]
    mod = importlib.import_module(module)
    if kind == "sub":
        return mod.main([cmd] + rest) or 0
    return mod.main(rest) or 0


if __name__ == "__main__":
    raise SystemExit(main())
