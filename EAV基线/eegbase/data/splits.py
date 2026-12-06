"""划分协议。每个协议返回一组 Fold(训练 / 验证 / 测试 的全局窗口下标)。

已实现:
  loso     留一被试: 每折 1 个被试做测试;剩余被试里再随机留 n_val_subjects 个做验证(早停用),其余训练。
  split73  EAV 官方式被试内划分(逐被试单独训练):
           对每个被试、每个类别,把该类的 trial 按录制顺序排好,前 train_ratio(默认 70%)的 trial 训练,
           后面的 trial 测试(在 trial 边界切,同一 trial 的窗口不会跨集合)。
           EAV 官方代码 EAVDataSplit.get_split(h_idx=56) 是"每类前 56 个窗口训练、后 24 个测试",
           每类 20 个 trial x 4 个窗口 = 80 个窗口,56 = 14 个 trial x 4,所以与这里的 trial 级划分完全等价。
           官方没有验证集;为了能按精度早停又不偷看测试集,从训练部分的"尾部" val_ratio_of_train 比例的 trial
           (每类至少留 1 个,如果该类训练 trial >= 3)划出验证集。测试集与官方测试集完全相同。
新协议在 PROTOCOLS 里注册即可。
"""
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Fold:
    fold_id: int
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    info: dict = field(default_factory=dict)


def _round_half_up(x):
    return int(np.floor(x + 0.5))


def _trial_table(ds, subject):
    """某被试的 trial 列表: [(trial_id, class, window_indices)],按 trial_id(录制顺序)升序。"""
    m = ds.meta
    idx = ds.valid[m["subject"][ds.valid] == subject]
    out = []
    for t in np.unique(m["trial"][idx]):
        w = idx[m["trial"][idx] == t]
        ys = np.unique(ds.y[w])
        assert len(ys) == 1, f"subject {subject} trial {t} has mixed labels {ys}"
        out.append((int(t), int(ys[0]), w))
    return out


def _split_counts(n, train_ratio):
    n_tr = _round_half_up(train_ratio * n)
    if n >= 2:
        n_tr = min(max(n_tr, 1), n - 1)       # 至少各留 1 个 trial
    else:
        n_tr = n
    return n_tr


def loso(ds, cfg, seed):
    subs = [int(s) for s in ds.subjects]
    n_val = int(cfg.get("val_subjects", 3))
    sub_of = ds.meta["subject"]
    folds = []
    for i, s in enumerate(subs):
        rest = [x for x in subs if x != s]
        rng = np.random.RandomState(seed * 1000 + i)
        val_s = sorted(int(v) for v in rng.choice(rest, size=min(n_val, len(rest) - 1), replace=False)) if n_val > 0 else []
        tr_s = [x for x in rest if x not in val_s]
        pick = lambda ss: ds.valid[np.isin(sub_of[ds.valid], ss)]  # noqa: E731
        folds.append(Fold(i, f"loso_sub{s:02d}", pick(tr_s), pick(val_s), pick([s]),
                          info=dict(test_subject=s, val_subjects=val_s, train_subjects=tr_s)))
    return folds


def split73(ds, cfg, seed):
    train_ratio = float(cfg.get("train_ratio", 0.7))
    val_ratio = float(cfg.get("val_ratio_of_train", 0.2))
    folds = []
    for i, s in enumerate(int(x) for x in ds.subjects):
        table = _trial_table(ds, s)
        tr_w, va_w, te_w = [], [], []
        per_class = {}
        for c in sorted({c for _, c, _ in table}):
            trials = [(t, w) for t, cc, w in table if cc == c]
            n = len(trials)
            n_tr = _split_counts(n, train_ratio)
            tr, te = trials[:n_tr], trials[n_tr:]
            n_va = 0
            if n_tr >= 3 and val_ratio > 0:
                n_va = min(max(_round_half_up(val_ratio * n_tr), 1), n_tr - 1)
            if n_va > 0:
                tr, va = tr[:-n_va], tr[-n_va:]
            else:
                va = []
            tr_w += [w for _, w in tr]
            va_w += [w for _, w in va]
            te_w += [w for _, w in te]
            per_class[c] = dict(n_trials=n, train=len(tr), val=len(va), test=len(te))
        cat = lambda L: np.sort(np.concatenate(L)) if L else np.array([], dtype=np.int64)  # noqa: E731
        folds.append(Fold(i, f"split73_sub{s:02d}", cat(tr_w), cat(va_w), cat(te_w),
                          info=dict(test_subject=s, per_class_trials=per_class)))
    return folds


PROTOCOLS = {"loso": loso, "split73": split73}


def make_folds(ds, protocol_cfg: dict, seed: int):
    name = protocol_cfg["name"]
    if name not in PROTOCOLS:
        raise ValueError(f"unknown protocol {name}; available: {list(PROTOCOLS)}")
    folds = PROTOCOLS[name](ds, protocol_cfg, seed)
    # 安全检查: 三个集合互不重叠
    for f in folds:
        a, b, c = set(f.train.tolist()), set(f.val.tolist()), set(f.test.tolist())
        assert not (a & b) and not (a & c) and not (b & c), f"fold {f.name} has overlapping sets"
    return folds
