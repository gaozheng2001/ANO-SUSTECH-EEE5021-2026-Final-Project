"""产物落盘：data（npz/json）、figures（png）、logs（txt）。"""
import json
import os
from datetime import datetime


def stamp() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def save_npz(paths, name, **arrays):
    import numpy as np
    p = os.path.join(paths.data, f"{name}.npz")
    np.savez(p, **arrays)
    return p


def _json_default(o):
    """numpy 标量/数组 → Python 原生类型（Inf/NaN 写成字符串，便于回读）。"""
    import numpy as np, math
    if isinstance(o, np.ndarray):
        return [_json_default(v) for v in o.tolist()]
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return "inf" if math.isinf(v) else ("nan" if math.isnan(v) else v)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    raise TypeError(f"不可序列化: {type(o)}")


def save_json(paths, name, obj):
    p = os.path.join(paths.data, f"{name}.json")
    with open(p, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=_json_default)
    return p


def open_log(paths, name):
    """返回 (file, path)：调用方负责 close。"""
    p = os.path.join(paths.logs, f"{name}-{stamp()}.log")
    return open(p, "w", encoding="utf-8"), p


class Tee:
    """同时写终端与日志文件。"""
    def __init__(self, fh):
        import sys
        self.fh, self.stdout = fh, sys.stdout

    def write(self, s):
        self.stdout.write(s); self.fh.write(s)

    def flush(self):
        self.stdout.flush(); self.fh.flush()
