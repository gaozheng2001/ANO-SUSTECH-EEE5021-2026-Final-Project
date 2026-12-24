"""导出动画演示数据（均匀 vs 最优装填的真实仿真快照）→ report/midterm2/demo/。"""
import json, os
import numpy as np
from core import physics
from core.paths import PROJECT_ROOT

A, N, T, M, GAMMA = 20.0, 100, 2.0, 2000, 1.0
REC = 10                                    # 每 10 步存一帧（0.01 s）
T_SNAP = 0.5                                # 动画只取前 0.5 s（t90 在 0.086–0.245）
OUT = os.path.join(PROJECT_ROOT, "report", "midterm2", "demo")

CASES = [
    dict(key="uniform", label="均匀装填 (b=0)",      b=0.0,    k=1.0,   phi=0.0,   note="核精确：控制器把 λ 完全抵消"),
    dict(key="optimal", label="最优装填 (b≈a)",      b=20.0,   k=1.0,   phi=2.554, note="形状失配把能量推向快衰减模态（λmin≥0 合法点）"),
]


def main(argv=None):
    os.makedirs(OUT, exist_ok=True)
    out = dict(meta=dict(a=A, gamma=GAMMA, N=N, T=T, M=M, dt=T/M, t90_frac=0.1,
                         record_every=REC, u0="sin(pi*x) with U(0)-compatibility"),
               cases=[])
    for c in CASES:
        lam = lambda x, _c=c: physics.lam_profile(A, _c["b"], _c["k"], _c["phi"], x)
        r = physics.sim_closedloop(lam, N=N, T=T, dt=T/M, gamma=GAMMA, lamhat0=A,
                                   recordEvery=REC)
        nu = r["nu"]; thr = 0.1 * nu[0]
        # 只保留前 T_SNAP 秒的帧
        keep = r["snap_t"] <= T_SNAP + 1e-12
        snap_t, snap_u = r["snap_t"][keep], r["snap_u"][keep]
        out["cases"].append(dict(
            key=c["key"], label=c["label"], note=c["note"],
            b=c["b"], k=c["k"], phi=c["phi"],
            t90=(None if not np.isfinite(r["t90"]) else float(r["t90"])),
            thr=float(thr), nu0=float(nu[0]),
            x=[round(float(v), 5) for v in r["x"]],
            lam=[round(float(v), 4) for v in r["lam"]],
            t=[round(float(v), 5) for v in snap_t],
            u=[[round(float(v), 6) for v in row] for row in snap_u],
            # ‖u‖ 的时间序列（与快照不同步，单独给，画收敛曲线用）
            nu_t=[round(float(v), 5) for v in r["t"][r["t"] <= T_SNAP + 1e-12]],
            nu=[round(float(v), 6) for v in nu[r["t"] <= T_SNAP + 1e-12]],
        ))
        print(f"{c['key']:8s} t90={r['t90']:.4f}  frames={r['snap_u'].shape[0]}  "
              f"lam=[{r['lam'].min():.2f},{r['lam'].max():.2f}]  Umax={r['Umax']:.3f}")

    p = os.path.join(OUT, "demo_data.json")
    json.dump(out, open(p, "w", encoding="utf-8"), ensure_ascii=False)
    print(f"\n已导出 {p}  ({os.path.getsize(p)/1024:.0f} KB)")

    # 同时写成 JS（让 demo.html 可以直接 file:// 双击打开，不受 fetch 的 CORS 限制）
    pj = os.path.join(OUT, "demo_data.js")
    with open(pj, "w", encoding="utf-8") as f:
        f.write("// 由 code/experiments/export_demo.py 生成，勿手改\nwindow.DEMO_DATA = ")
        json.dump(out, f, ensure_ascii=False)
        f.write(";\n")
    print(f"已导出 {pj}  ({os.path.getsize(pj)/1024:.0f} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
