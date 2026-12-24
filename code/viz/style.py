"""统一的作图风格与输出目录（viz 包内共用）。

- 输出统一写到 `figures/viz/`；
- 中文字体用本机有的 Noto Sans CJK JP（含简体字形），负号用 ASCII 以免缺字形；
- 300 dpi、字号 12–13，缩进报告/PPT 后仍清晰。
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from core.paths import FIGURES_DIR, ensure_dirs

OUT_DIR = FIGURES_DIR / "viz"

# 语义固定的一套颜色（与 viz-kit 的偏好一致）
C = dict(blue="#2563eb", orange="#ea580c", green="#16a34a", red="#dc2626",
         gray="#64748b", slate="#475569", teal="#0f766e", purple="#7c3aed",
         gold="#ca8a04", lightgreen="#bbf7d0", lightred="#fecaca")


def setup(font_size=12):
    """统一 rcParams（幂等，可重复调用）。"""
    plt.rcParams.update({
        "font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "font.size": font_size,
        "axes.titlesize": font_size + 1,
        "axes.labelsize": font_size,
        "legend.fontsize": max(9, font_size - 2),
        "figure.dpi": 110,
    })


def save(fig, name):
    """保存到 figures/viz/<name>，返回路径（自动建目录）。"""
    ensure_dirs()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p = OUT_DIR / name
    fig.savefig(p, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"图: {p}")
    return str(p)
