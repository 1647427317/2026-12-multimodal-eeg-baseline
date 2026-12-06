"""把缓存包装成统一的数据集对象(标签生成、窗口有效性、trial 级信息)。"""
from dataclasses import dataclass, field

import numpy as np

from .cache import load_cache


@dataclass
class EEGDataset:
    X: np.ndarray                 # memmap [N, C, T] float32(全部窗口,未筛选)
    meta: dict                    # 每个窗口一行的元数据数组(长度 N)
    info: dict                    # 缓存里的 info.json
    y: np.ndarray                 # [N] int64,类别标签;无效窗口为 -1
    valid: np.ndarray             # [M] 有效窗口的全局下标(升序)
    class_names: list
    n_classes: int
    extra: dict = field(default_factory=dict)

    @property
    def subjects(self):
        return np.unique(self.meta["subject"][self.valid])

    @property
    def n_chans(self):
        return int(self.X.shape[1])

    @property
    def n_times(self):
        return int(self.X.shape[2])

    @property
    def fs(self):
        return float(self.info["fs"])


def load_dataset(data_cfg: dict) -> EEGDataset:
    X, meta, info = load_cache(data_cfg["cache_dir"], mmap=True)
    n = X.shape[0]
    valid = np.ones(n, dtype=bool)
    name = info["dataset"]
    extra = {}
    if name == "daamee":
        dim = data_cfg.get("label", "valence")
        col = info["label_columns"].index(dim)
        thr = float(data_cfg.get("label_threshold", 5.0))
        rule = data_cfg.get("label_rule", "gt")      # "gt": rating > 5 为高(作者写法);"ge": >= 5
        yc = meta["y_cont"][:, col]
        valid &= ~np.isnan(yc)
        y = (yc > thr if rule == "gt" else yc >= thr).astype(np.int64)
        class_names = [f"low_{dim}", f"high_{dim}"]
        if not data_cfg.get("include_practice", True):
            valid &= meta["trial"] != 0
        extra = dict(label=dim, threshold=thr, label_rule=rule)
    elif name == "eav":
        y = meta["y"].astype(np.int64)
        class_names = list(info["class_names"])
    else:
        raise ValueError(f"unknown dataset {name}")
    sel = data_cfg.get("subjects")                    # 可选:只用部分被试(调试用)
    if sel:
        valid &= np.isin(meta["subject"], np.array(sel))
    y = np.where(valid, y, -1)
    return EEGDataset(X=X, meta=meta, info=info, y=y, valid=np.where(valid)[0],
                      class_names=class_names, n_classes=len(class_names), extra=extra)