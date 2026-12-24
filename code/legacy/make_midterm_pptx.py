#!/usr/bin/env python3
"""生成中期汇报 PPTX（9 页）——可编辑文本/表格 + 内嵌视频。

早期路线（手工排版 9 页），现已由「beamer(tex) → pages300 PNG → assemble_pptx.py」取代：
**不要再跑本脚本**，它的 OUT 与正式交付的 midterm-slides.pptx 同名，会直接覆盖。

用法（用装了 python-pptx 的环境）：
    python make_midterm_pptx.py
输出：report/midterm/midterm-slides.pptx
"""
import os
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
MID = os.path.join(ROOT, "report", "midterm")
AST = os.path.join(MID, "assets")
OUT = os.path.join(MID, "midterm-slides.pptx")

FONT = "Noto Sans CJK SC"
INK = RGBColor(0x1E, 0x29, 0x3B)      # 正文深灰
DIM = RGBColor(0x64, 0x74, 0x8B)      # 次要
ORANGE = RGBColor(0xED, 0x6C, 0x00)   # 强调（最优/不均）
CYAN = RGBColor(0x0E, 0x74, 0x90)     # 强调（谱/方法）
GREEN = RGBColor(0x04, 0x78, 0x57)    # 结论
LIGHT = RGBColor(0xF1, 0xF5, 0xF9)

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
SW, SH = 13.333, 7.5


def txbox(slide, x, y, w, h, text="", size=18, bold=False, color=INK,
          align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP, spacing=1.15, font=FONT):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = spacing
    r = p.add_run(); r.text = text
    r.font.size, r.font.bold, r.font.name = Pt(size), bold, font
    r.font.color.rgb = color
    return tb


def title(slide, text, sub=None):
    txbox(slide, 0.7, 0.42, SW - 1.4, 0.7, text, size=30, bold=True)
    bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.7), Inches(1.12),
                                 Inches(1.5), Pt(3))
    bar.fill.solid(); bar.fill.fore_color.rgb = ORANGE; bar.line.fill.background()
    if sub:
        txbox(slide, 0.7, 1.24, SW - 1.4, 0.4, sub, size=15, color=DIM)


def bullets(slide, x, y, w, items, size=18, gap=0.06, bullet="•", color=INK):
    """items: list of (text, level) 或 str"""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(0.4 * len(items) + 0.4))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        text, lvl = (it, 0) if isinstance(it, str) else it
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = 1.2
        p.space_after = Pt(6 + 6 * lvl)
        r = p.add_run()
        r.text = (f"{bullet}  " if lvl == 0 else "–  ") + text
        r.font.size = Pt(size - 2 * lvl); r.font.name = FONT
        r.font.color.rgb = color if lvl == 0 else DIM
        p.level = lvl
    return tb


def table(slide, x, y, w, rows, col_w=None, header=True, size=15, row_h=0.42):
    nr, nc = len(rows), len(rows[0])
    shp = slide.shapes.add_table(nr, nc, Inches(x), Inches(y), Inches(w), Inches(row_h * nr))
    tbl = shp.table
    if col_w:
        for i, cw in enumerate(col_w):
            tbl.columns[i].width = Inches(cw)
    for r in range(nr):
        tbl.rows[r].height = Inches(row_h)
        for c in range(nc):
            cell = tbl.cell(r, c)
            cell.text = ""
            p = cell.text_frame.paragraphs[0]
            run = p.add_run(); run.text = str(rows[r][c])
            run.font.size = Pt(size); run.font.name = FONT
            run.font.bold = bool(header and r == 0)
            run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF) if (header and r == 0) else INK
            cell.fill.solid()
            cell.fill.fore_color.rgb = CYAN if (header and r == 0) else (
                LIGHT if r % 2 == 0 else RGBColor(0xFF, 0xFF, 0xFF))
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
    return tbl


def note(slide, text, y=6.75):
    txbox(slide, 0.7, y, SW - 1.4, 0.4, text, size=12, color=DIM)


# ============================================================ P1 标题
s = prs.slides.add_slide(BLANK)
txbox(s, 0.9, 2.25, 11.6, 0.5, "Advanced Nonlinear Optimization · Progress Presentation", size=16, color=DIM)
txbox(s, 0.9, 2.75, 11.6, 1.5,
      "管式反应器中的空间变反应速率分布优化", size=44, bold=True, spacing=1.1)
txbox(s, 0.9, 4.05, 11.6, 0.7,
      "Surrogate-Assisted Optimization of Spatially Varying Reaction-Rate Profiles",
      size=20, color=DIM)
bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.9), Inches(4.85), Inches(3.0), Pt(4))
bar.fill.solid(); bar.fill.fore_color.rgb = ORANGE; bar.line.fill.background()
txbox(s, 0.9, 5.15, 11.6, 0.45, "Group 12（单人组） · 2026 秋 · 2026-12-03", size=16, color=INK)

# ============================================================ P2 三行分工 + demo 截图
s = prs.slides.add_slide(BLANK)
title(s, "控制器不动，我们改反应器",
      "同一根管子、同样的总催化剂量，只改“催化剂怎么铺”")
rows = [["", "内容"],
        ["控制什么", "右端可调换热器的温度 U(t)，把管内温度偏差 u(x,t) 压回设定点"],
        ["优化什么", "催化剂沿管怎么铺：λ(x)=a+b·sin(2πkx+φ) 的 b、k、φ"],
        ["目标", "恢复时间 t₉₀ 最短；总催化剂量固定 ∫λ dx = a = 20"]]
table(s, 0.7, 1.85, 6.55, rows, col_w=[1.35, 5.2], size=13, row_h=0.85)
txbox(s, 0.7, 5.35, 6.55, 0.9,
      "一句话：控制的是右端换热器的温度旋钮；优化的是催化剂沿管怎么铺。",
      size=15, color=GREEN, bold=True, spacing=1.25)
img = os.path.join(AST, "demo_frame_t050.png")
if os.path.exists(img):
    s.shapes.add_picture(img, Inches(7.5), Inches(1.85), width=Inches(5.2))
note(s, "左：均匀装填（λ 处处相同）　右：最优装填（活性峰靠控制端）")

# ============================================================ P3 核精确反而最慢
s = prs.slides.add_slide(BLANK)
title(s, "为什么形状重要：核精确反而最慢",
      "两个算例初始场完全相同，唯一差别是 λ(x)")
rows = [["装填方式", "λ 的范围", "t₉₀"],
        ["均匀（b = 0，控制器核精确匹配）", "[20, 20]", "0.245 s"],
        ["最优（b ≈ a，峰在 x ≈ 0.8）", "[−0.2, 38.7]", "0.087 s（快 2.8×）"]]
table(s, 0.7, 1.9, 7.2, rows, col_w=[3.9, 1.7, 1.6], size=15, row_h=0.6)
txbox(s, 0.7, 3.75, 7.2, 1.5,
      "机制：均匀装填时控制器把 λ 完全抵消 ⇒ 闭环退化为目标系统 ⇒ "
      "收敛率被钉在 π²（t₉₀ ≈ ln10/π² = 0.233）；\n"
      "失配反而把能量推向衰减更快的模态 ⇒ 快 2.8 倍。",
      size=15, color=INK, spacing=1.35)
txbox(s, 0.7, 5.35, 7.2, 1.2,
      "更硬的证据：λ ≡ a 时“多放催化剂不加速”—— a 从 10 到 40，"
      "t₉₀ 恒为 0.245 s，只有执行器峰值从 0.86 涨到 1.57。",
      size=14, color=ORANGE, spacing=1.3)
if os.path.exists(img):
    s.shapes.add_picture(img, Inches(8.15), Inches(1.9), width=Inches(4.55))
note(s, "右图：同一初始场在 t=0.05 s 的瞬间——右（最优）已明显更淡")

# ============================================================ P4 demo 视频
s = prs.slides.add_slide(BLANK)
title(s, "演示：两个反应器同步演化", "左 = 均匀装填　右 = 最优装填　下方 = ‖u‖ 衰减曲线")
movie = os.path.join(MID, "demo", "demo.mp4")
poster = os.path.join(AST, "demo_frame_t050.png")
if os.path.exists(movie):
    s.shapes.add_movie(movie, Inches(0.9), Inches(1.8), Inches(8.6), Inches(5.4),
                       poster_frame_image=poster, mime_type="video/mp4")
    txbox(s, 9.8, 1.9, 3.0, 3.6,
          "看点\n\n"
          "• t = 0.12 s 时：\n   右侧只剩 3%\n   左侧还有 34%\n\n"
          "• 两条曲线的 t₉₀\n   相差 2.8 倍\n\n"
          "• 点击画面播放",
          size=14, color=INK, spacing=1.35)
else:
    txbox(s, 0.9, 3.0, 11.5, 1.0, "（视频缺失）", size=20, color=DIM)

# ============================================================ P5 形式化
s = prs.slides.add_slide(BLANK)
title(s, "问题形式化", "决策变量是“对象”，不是“控制器”")
txbox(s, 1.2, 2.0, 10.9, 1.0,
      "min (b, k, φ)  t₉₀      s.t.   ∫₀¹ λ(x) dx = a,   b ∈ [0, a],   k ∈ [1, 4],   φ ∈ [0, 2π)",
      size=22, bold=True, color=CYAN, align=PP_ALIGN.CENTER, spacing=1.2)
bullets(s, 0.9, 3.35, 11.5, [
    "a 是外生给定的“总剂量”（∫λ=a），不作决策变量；b 的上界由物理定（要求 λ_min ≥ 0）",
    "t₉₀ = inf{ t : ‖u‖_L² ≤ 0.1‖u₀‖ }；未在时程内收敛记 ∞（右删失，由分类器处理）",
    "不是控制设计：决策变量全是反应器的空间参数，控制器、增益核、先验全部固定",
], size=16)
note(s, "“λ(x) 是制造时定死的空间属性，不能在运行中逐点调”——这是与“控制设计”的区别")

# ============================================================ P6 方法
s = prs.slides.add_slide(BLANK)
title(s, "方法：物理粗模型 + 代理优化", "一次真仿真 1.6 s，谱只需 13 ms")
steps = [("① 候选池", "LHS 采样 400 点\n(b, k, φ)"),
         ("② 粗模型", "冻结谱 max Re μ\n一次 eig，13 ms"),
         ("③ 精筛", "按谱排序取前 12 点\n做真仿真"),
         ("④ 代理", "GP 拟合 log t₉₀\n谱作均值函数"),
         ("⑤ 迭代", "约束 EI 选点\n连续局部优化")]
x0, wcard, gap = 0.62, 2.32, 0.24
for i, (h, d) in enumerate(steps):
    x = x0 + i * (wcard + gap)
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(2.0),
                              Inches(wcard), Inches(1.75))
    card.fill.solid(); card.fill.fore_color.rgb = LIGHT
    card.line.color.rgb = RGBColor(0xD9, 0xE0, 0xEA)
    txbox(s, x + 0.1, 2.12, wcard - 0.2, 0.4, h, size=14, bold=True, color=CYAN)
    txbox(s, x + 0.1, 2.55, wcard - 0.2, 1.0, d, size=11.5, color=INK, spacing=1.25)
    if i < len(steps) - 1:
        ar = s.shapes.add_shape(MSO_SHAPE.RIGHT_ARROW, Inches(x + wcard + 0.02),
                                Inches(2.72), Inches(0.2), Inches(0.22))
        ar.fill.solid(); ar.fill.fore_color.rgb = RGBColor(0x94, 0xA3, 0xB8)
        ar.line.fill.background()
bullets(s, 0.7, 4.15, 11.9, [
    "物理粗模型：控制器固定时（冻结自适应 γ=0）闭环严格线性，谱一次 eig 就精确，t₉₀ ≈ ln10/|μ|",
    "比例因子（AMMO）：β = t₉₀ / (ln10/|μ|) = 1.06 ± 0.05（24 个设计）⇒ 一阶修正即够用",
    "分工：谱负责“排序 / 筛选”，真仿真负责“给数值”，两者由 β 校准",
], size=15)
note(s, "对应课程 Lecture 10 的 hybrid 代理（物理 + 数据修正）与 Lecture 11 的模型管理")

# ============================================================ P7 四条结果
s = prs.slides.add_slide(BLANK)
title(s, "已完成的实验结果", "a = 20，γ = 1，N = 100，M = 2000（dt/h² = 10，已验证收敛）")
bullets(s, 0.7, 1.75, 7.3, [
    "最优装填：b* = 19.46 ≈ 0.97a，k* = 1.079，φ* = 2.36（峰在 x ≈ 0.8）⇒ t₉₀* = 0.090 s，"
    "高保真复核 0.0895（差 0.56%）",
    "尺度不变：k*、φ* 与 a 无关，只有 b* 随 a 放大（a = 15/20/25/30 四档验证）",
    "相位是硬约束：仅 58% 的 φ 可行；保持 105% 性能的窗口只有 15°",
    "γ 不敏感：γ = 0.1–10 时 t₉₀ 恒为 0.0900（相对变化 0.0%）⇒ 固定 γ = 1、不进决策空间",
], size=15)
fig = os.path.join(AST, "fig_optimal_shape.png")
if os.path.exists(fig):
    s.shapes.add_picture(fig, Inches(8.15), Inches(1.8), width=Inches(4.55))
note(s, "左：最优 λ(x) 把活性堆在靠近控制端的一侧；右图上：收敛曲线，下：λ 形状")

# ============================================================ P8 算法侧进展
s = prs.slides.add_slide(BLANK)
title(s, "算法与实现进展")
bullets(s, 0.7, 1.8, 11.9, [
    "框架已模块化：main.py（CLI）+ opt()（候选池→粗模型→精筛→迭代）+ 可替换策略（初始设计 / 代理 / 采集）",
    "Python + numba 实现：核求解 0.204 ms（比 MATLAB 快 24×），整步快约 8×",
    "代理 vs 基线（同预算 B=60）：达到 0.12 所需仿真次数 2 次（无先验 30 次，纯随机/LHS 60 次都达不到）",
    "数值可信：CN 隐式 vs CFL 显式交叉验证 t₉₀ 差 0.02–0.05%；M 扫描确认 dt/h² = 10 已收敛",
], size=16)

# ============================================================ P9 计划
s = prs.slides.add_slide(BLANK)
title(s, "进度与下一步", "16 教学周：w12 提案 → w14 中期 → w16 终期 + 报告")
rows = [["阶段", "内容", "状态"],
        ["w11–w13", "数值内核、优化框架、物理演示 demo、口径核查", "已完成"],
        ["w14（现在）", "中期汇报：最优装填 + 四条结论", "进行中"],
        ["w15", "(a,k) 地势图、相位公差窗口细化、多保真与基线完整对比", "计划"],
        ["w16", "终期汇报 12/22、12/24；报告 12/28", "计划"]]
table(s, 0.7, 1.9, 11.9, rows, col_w=[1.9, 8.0, 2.0], size=14, row_h=0.62)
txbox(s, 0.7, 5.3, 11.9, 0.9,
      "单人组：AI 助手辅助编码、作图与排版；机时 < 4 CPU-hour。",
      size=15, color=DIM, spacing=1.3)

os.makedirs(MID, exist_ok=True)
prs.save(OUT)
print(f"已生成 {OUT}  （{len(prs.slides.__iter__.__self__._sldIdLst)} 页）")
