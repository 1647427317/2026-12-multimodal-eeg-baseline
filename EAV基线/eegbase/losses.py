"""损失函数注册表。

约定: criterion(out, y, batch) -> (loss: Tensor, logs: dict[str, float])
  out   模型输出(logits 张量,或含 'logits' 键的 dict,后续对比学习分支可在 dict 里放特征)
  y     标签 [B]
  batch 字典,含 x / y / idx(全局窗口下标) / subject / trial 等,后续做按被试 / 按曲目的对比损失时用
改进损失:写一个新的工厂函数,在 LOSSES 里注册即可,不用动训练器。
"""
import numpy as np
import torch
import torch.nn.functional as F


def _logits(out):
    return out["logits"] if isinstance(out, dict) else out


def ce_loss(cfg, n_classes, class_counts=None):
    ls = float(cfg.get("label_smoothing", 0.0))
    weight = None
    if cfg.get("class_weight") == "balanced" and class_counts is not None:
        c = np.maximum(np.asarray(class_counts, dtype=np.float64), 1.0)
        weight = torch.tensor(c.sum() / (len(c) * c), dtype=torch.float32)

    def fn(out, y, batch=None):
        w = weight.to(y.device) if weight is not None else None
        loss = F.cross_entropy(_logits(out), y, weight=w, label_smoothing=ls)
        return loss, {"ce": float(loss.detach())}
    return fn


LOSSES = {"ce": ce_loss}


def build_loss(loss_cfg: dict, n_classes: int, class_counts=None):
    name = loss_cfg.get("name", "ce")
    if name not in LOSSES:
        raise ValueError(f"unknown loss {name}; available: {list(LOSSES)}")
    return LOSSES[name](loss_cfg, n_classes, class_counts)
