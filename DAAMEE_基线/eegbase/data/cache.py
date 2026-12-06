"""预处理缓存的读写。

缓存目录结构(两个数据集通用):
    X.npy        float32 [N, C, T]   所有被试的全部窗口(波形,已预处理)
    meta.npz     每个窗口一行的元数据数组(subject / trial / win / y ...)
    info.json    数据集名、采样率、通道名、类别名、预处理说明
"""
from pathlib import Path

import numpy as np

from ..utils import dump_json, load_json


def save_cache(out_dir, X, meta: dict, info: dict):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.save(out_dir / "X.npy", np.ascontiguousarray(X, dtype=np.float32))
    np.savez(out_dir / "meta.npz", **meta)
    dump_json(info, out_dir / "info.json")


def load_cache(cache_dir, mmap=True):
    cache_dir = Path(cache_dir)
    X = np.load(cache_dir / "X.npy", mmap_mode="r" if mmap else None)
    z = np.load(cache_dir / "meta.npz", allow_pickle=False)
    meta = {k: z[k] for k in z.files}
    info = load_json(cache_dir / "info.json")
    return X, meta, info
