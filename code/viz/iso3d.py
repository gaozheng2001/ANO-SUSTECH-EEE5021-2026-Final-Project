"""3D 等值面（“地质图”）：把 6 万点散点换成嵌套半透明包络面。

    python main.py viz iso --tag a20              # 单档静态图（matplotlib 3D）
    python main.py viz iso-all                    # 9 档抽样拼图
    python main.py viz iso-export --tags a5,...,a45 --out ../report/viz-kit/dataset/iso

每档的规则网格 (b,k,φ) 用 marching cubes 提三层等值面：
  外轮廓  t90 <= 0.245 s（跑赢均匀装填）
  中层    t90 <= 0.12 s
  内芯    t90 <= 1.15 * t90*（最优盆地）
φ 方向先拼两个周期再做等值面，避免盆地被 0/2π 劈开。
"""
import argparse
import glob
import json
import os
import sys

import numpy as np

from core.paths import DATA_DIR
from viz.style import C, save, setup


def _grid(tag):
    name = str(tag) if str(tag).startswith("a") else f"a{tag}"
    d = np.load(os.path.join(DATA_DIR, f"landscape-{name}.npz"))
    nb, nk, nphi = (int(v) for v in d["shape"])
    g = np.asarray(d["t90"], float).reshape(nb, nk, nphi)
    b, k, phi = (np.asarray(d[v], float) for v in ("b", "k", "phi"))
    return g, b, k, phi


def _meshes(tag):
    """返回 [(level, verts_phys, faces)]；verts 已换到物理坐标 (b,k,φ)。"""
    from skimage import measure
    g, b, k, phi = _grid(tag)
    g = np.where(np.isfinite(g), g, np.inf)
    gmin = float(np.nanmin(g))
    # φ 周期拼接（2 个周期），再在拼接后的索引上取等值面
    gg = np.concatenate([g, g], axis=2)
    levels = [0.245, 0.12, 1.15 * gmin]
    out = []
    nb, nk, nphi = g.shape
    for lv in sorted(set(round(v, 6) for v in levels)):
        if not np.isfinite(lv):
            continue
        v, f, _, _ = measure.marching_cubes(gg, level=lv, spacing=(1, 1, 1))
        # 索引 → 物理坐标；φ 在 2 个周期内，折叠回 0..2π 以外的连续坐标（前端自行处理周期）
        bb = b[0] + v[:, 0] * (b[1] - b[0])
        kk = k[0] + v[:, 1] * (k[1] - k[0])
        pp = v[:, 2] * (2 * np.pi / nphi)
        keep = (pp >= -1e-9) & (pp <= 2 * np.pi + 1e-9)
        f = f[keep[f].all(axis=1)]                      # 丢掉跨周期的面片
        out.append((float(lv), np.column_stack([bb, kk, pp]), f.astype(np.int32)))
    return out


def plot_iso(tag="a20", out=None):
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    setup(10)
    g, b, k, phi = _grid(tag)
    gmin = float(np.nanmin(np.where(np.isfinite(g), g, np.inf)))
    meshes = _meshes(tag)
    colors = {0.12: C["teal"], 1.15 * gmin: C["gold"]}
    fig = plt.figure(figsize=(8.4, 7.4))
    ax = fig.add_subplot(111, projection="3d")
    # 从外到内画（外轮廓最淡）
    for lv, verts, faces in sorted(meshes, key=lambda m: -m[0]):
        if lv == 0.245:
            continue                                     # 外轮廓在 3D 里会糊成一大团，静态图不画
        if abs(lv - 0.12) < 1e-9:
            col, alpha = C["teal"], 0.32
        else:
            col, alpha = C["gold"], 0.85
        pc = Poly3DCollection(verts[faces], alpha=alpha, facecolor=col,
                              edgecolor="none", linewidths=0)
        ax.add_collection3d(pc)
    a = float(tag.lstrip("a")) if str(tag).startswith("a") else 20.0
    r = gmin
    ax.set_xlim(0, b[-1]); ax.set_ylim(k[0], k[-1]); ax.set_zlim(0, 2 * np.pi)
    ax.set_xlabel("$b$"); ax.set_ylabel("$k$"); ax.set_zlabel("$\\varphi$")
    ax.set_title(f"a={a:g}: nested iso-surfaces (spectral prediction, one $\\varphi$ period)\n"
                 f"cyan = $t_{{90}} \\leq$ 0.12 s, gold = $\\leq 1.15\\times${r:.4f} s "
                 f"(0.245 s envelope omitted for clarity)", fontsize=10.5)
    ax.view_init(elev=24, azim=-58)
    return save(fig, out or f"fig_iso_{tag}.png")


def export_meshes(tags, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for tag in tags:
        meshes = _meshes(tag)
        payload = dict(tag=tag, axes=dict(b=list(map(float, _grid(tag)[1])),
                                          k=list(map(float, _grid(tag)[2])),
                                          phi=list(map(float, _grid(tag)[3]))),
                       levels=[])
        for lv, verts, faces in meshes:
            payload["levels"].append(dict(level=lv,
                                          verts=verts.astype(float).round(5).tolist(),
                                          faces=faces.tolist()))
        p = os.path.join(out_dir, f"iso-{tag}.json")
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False)
        pj = os.path.join(out_dir, f"iso-{tag}.js")
        with open(pj, "w", encoding="utf-8") as fh:
            fh.write("window.ISO_DATA = window.ISO_DATA || {};\n")
            fh.write(f"window.ISO_DATA[{tag!r}] = ")
            json.dump(payload, fh, ensure_ascii=False)
            fh.write(";\n")
        print(f"mesh: {p}  ({len(payload['levels'])} 层, {os.path.getsize(p)/1024:.0f} KB)")


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] in ("-h", "--help"):
        print("用法: python main.py viz <iso --tag a20 | iso-all | iso-export --tags ... --out DIR>")
        return 0
    cmd, rest = argv[0], argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", default="a20")
    ap.add_argument("--tags", default="a5,a10,a15,a20,a25,a30,a35,a40,a45")
    ap.add_argument("--out", default="")
    args = ap.parse_args(rest)
    if cmd == "iso":
        plot_iso(args.tag, args.out or None)
    elif cmd == "iso-export":
        out_dir = args.out or os.path.join(DATA_DIR, "viz", "iso")
        export_meshes([t.strip() for t in args.tags.split(",") if t.strip()], out_dir)
    elif cmd == "iso-all":
        tags = [t.strip() for t in args.tags.split(",") if t.strip()]
        for tag in tags:
            plot_iso(tag, None)
    else:
        print(f"未知子命令：{cmd}", file=sys.stderr); return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
