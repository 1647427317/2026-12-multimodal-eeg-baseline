"""通用小工具。"""
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np


def now_str(fmt="%Y-%m-%d_%H-%M-%S"):
    return datetime.now().strftime(fmt)


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


class NpEncoder(json.JSONEncoder):
    """让 json 能直接写 numpy 数值 / 数组 / Path。"""

    def default(self, o):
        if isinstance(o, np.integer):
            return int(o)
        if isinstance(o, np.floating):
            return None if np.isnan(o) else float(o)
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, Path):
            return str(o)
        return super().default(o)


def dump_json(obj, path, indent=2):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=indent, cls=NpEncoder)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


class Tee:
    """简易日志:同时打印并追加写文件(UTF-8)。"""

    def __init__(self, path):
        self.path = str(path)

    def __call__(self, *args):
        msg = " ".join(str(a) for a in args)
        line = f"[{datetime.now().strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def deep_update(base: dict, new: dict) -> dict:
    out = dict(base)
    for k, v in new.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_update(out[k], v)
        else:
            out[k] = v
    return out
