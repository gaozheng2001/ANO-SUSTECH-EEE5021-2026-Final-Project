"""viz 子命令分发（由 code/main.py 的 `viz` 命令调用，也可 `python -m viz.cli`）。

    python main.py viz review             # P0 六张评审图（figures/viz/）
    python main.py viz tolerance|sweeps|cost|xt|calib|ak
    python main.py viz landscape --tag a20
    python main.py viz landscape-anim --tags a5,a10,...,a45
    python main.py viz sweep-anim --scan a-scan
    python main.py viz t90-curve
    python main.py viz midterm-fig
    python main.py viz replay --tag a20 [--gif]
    python main.py viz slices|basins|terrain
    python main.py viz iso --tag a20 | iso-all | iso-export
    python main.py viz final-figs|final-anim|final-pptx
"""
import sys

from viz import curves, iso3d, landscape, midterm, replay, review, sweep_anim, terrain

REVIEW_CMDS = {"review", "tolerance", "sweeps", "cost", "xt", "calib", "ak", "polish", "acq", "localopt"}

HELP = """viz — 出图 / 动画（读 data/，写 figures/viz/）

    python main.py viz review             P0 六张评审图（全出）
    python main.py viz tolerance          相位公差（相对相位 + 不可行区上移）
    python main.py viz sweeps             三联扫描图（N/γ 加 ±5% 带）
    python main.py viz cost               成本-精度帕累托
    python main.py viz xt                 均匀 vs 最优的 x-t 时空热图
    python main.py viz calib              β 校准对角线图
    python main.py viz ak                 (a,k) 热图 + k*(a) / b*(a)
    python main.py viz polish             polish 消融对比（no-polish vs polish, 5 seeds）
    python main.py viz landscape --tag a20
    python main.py viz landscape-anim --tags a5,a10,...,a45
    python main.py viz sweep-anim --scan a-scan
    python main.py viz t90-curve
    python main.py viz midterm-fig
    python main.py viz replay --tag a20 [--gif]
    python main.py viz slices|basins|terrain
    python main.py viz iso --tag a20 | iso-all | iso-export
    python main.py viz final-figs          final-slide 图 → report/final/figs/
    python main.py viz final-anim          P14 a 扫描动画（mp4/gif/poster）
    python main.py viz final-pptx          由 pages300/ 组装最终 PPTX（嵌 3 段视频）
"""


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print(HELP)
        return 0
    cmd, rest = argv[0], argv[1:]
    if cmd in REVIEW_CMDS:
        return review.main([cmd] + rest) or 0
    if cmd == "landscape":
        return landscape.main(rest) or 0
    if cmd == "landscape-anim":
        return landscape.main(["--anim"] + rest) or 0
    if cmd == "sweep-anim":
        return sweep_anim.main(rest) or 0
    if cmd == "t90-curve":
        return curves.main(rest) or 0
    if cmd == "midterm-fig":
        return midterm.main(rest) or 0
    if cmd == "replay":
        return replay.main(rest) or 0
    if cmd in ("slices", "basins", "terrain"):
        return terrain.main([cmd] + rest) or 0
    if cmd in ("iso", "iso-all", "iso-export"):
        return iso3d.main([cmd] + rest) or 0
    if cmd == "final-figs":
        from viz.final import make_final_figs
        return make_final_figs.main(rest) or 0
    if cmd == "final-anim":
        from viz.final import make_p14_animation
        return make_p14_animation.main(rest) or 0
    if cmd == "final-pptx":
        from viz.final import assemble_pptx
        return assemble_pptx.main(rest) or 0
    print(f"未知 viz 子命令：{cmd}\n", file=sys.stderr)
    print(HELP)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
