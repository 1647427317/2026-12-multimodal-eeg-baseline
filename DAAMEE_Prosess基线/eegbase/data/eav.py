"""EAV (EEG-Audio-Video, Sci Data 2024, 42 人) 的 EEG 预处理 -> 缓存。

参照官方仓库 nubcico/EAV 的 Dataload_eeg.py:
  500 Hz -> resample_poly 降到 100 Hz -> Butterworth(5 阶) 带通 -> 每个 20 s trial 切 4 段 5 s -> 只留 speaking 任务。
与官方的差异(本框架自己的选择,均写入 info.json):
  * 带通用零相位 sosfiltfilt(官方是因果 sosfilt);带通 0.5-45 Hz(官方 main 块的取值)。
  * 在 trial 级(20 s)对每个通道做 z-score,再切窗(官方不做标准化)。
标签:
  .mat 里 label 是 (10, 200) 的 one-hot,10 行 = [NEU_LIS, NEU_SPE, SAD_LIS, SAD_SPE, ANG_LIS, ANG_SPE,
  HAP_LIS, HAP_SPE, REL_LIS, REL_SPE](官方脚本注释的触发码顺序),奇数行(1,3,5,7,9)为 speaking。
  本缓存把 speaking 的 5 个情绪重编码为 0..4 = Neutral / Sadness / Anger / Happiness / Calmness。
"""
from pathlib import Path

import numpy as np

CLASS_NAMES = ["Neutral", "Sadness", "Anger", "Happiness", "Calmness"]


def _process_subject(args):
    raw_root, sub, fs_orig, fs_target, band, order, win_sec, speaking_only = args
    import scipy.io as sio
    from scipy.signal import butter, resample_poly, sosfiltfilt

    root = Path(raw_root)
    eeg_dir = root / f"subject{sub}" / "EEG"
    mat = sio.loadmat(str(eeg_dir / f"subject{sub}_eeg.mat"))
    seg = np.array(mat["seg1"] if "seg1" in mat else mat["seg"], dtype=np.float64)  # (10000, 30, 200)
    label = np.array(sio.loadmat(str(eeg_dir / f"subject{sub}_eeg_label.mat"))["label"])  # (10, 200)
    n_t, n_ch, n_tr = seg.shape
    assert label.shape == (10, n_tr), label.shape

    # 200 个 trial 按录制顺序首尾相接 -> (200*10000, 30)
    cont = np.transpose(seg, (2, 0, 1)).reshape(n_tr * n_t, n_ch)
    del seg
    down = int(round(fs_orig / fs_target))
    ds = resample_poly(cont, up=1, down=down, axis=0)                      # (200*2000, 30)
    sos = butter(order, band, btype="bandpass", fs=fs_target, output="sos")
    ds = sosfiltfilt(sos, ds, axis=0)
    n_t2 = n_t // down
    trials = ds.reshape(n_tr, n_t2, n_ch)                                   # (200, 2000, 30)

    raw_cls = label.argmax(axis=0)                                          # 0..9
    keep = np.where(raw_cls % 2 == 1)[0] if speaking_only else np.arange(n_tr)
    win_len = int(round(win_sec * fs_target))
    n_win = n_t2 // win_len
    Xs, meta = [], {k: [] for k in ["subject", "trial", "rec_trial", "win", "y", "y_raw"]}
    for ti, rec in enumerate(keep):
        x = trials[rec].T                                                   # (30, 2000)
        x = (x - x.mean(axis=1, keepdims=True)) / (x.std(axis=1, keepdims=True) + 1e-8)
        for j in range(n_win):
            Xs.append(x[:, j * win_len:(j + 1) * win_len].astype(np.float32))
            meta["subject"].append(sub)
            meta["trial"].append(ti)
            meta["rec_trial"].append(int(rec))
            meta["win"].append(j)
            meta["y"].append((int(raw_cls[rec]) - 1) // 2 if speaking_only else int(raw_cls[rec]))
            meta["y_raw"].append(int(raw_cls[rec]))
    return sub, np.stack(Xs), {k: np.array(v) for k, v in meta.items()}


def build_eav_cache(raw_root, out_dir, subjects=range(1, 43), fs_orig=500, fs_target=100,
                    band=(0.5, 45.0), order=5, win_sec=5.0, speaking_only=True, n_procs=4, log=print):
    from multiprocessing import Pool
    from .cache import save_cache

    jobs = [(str(raw_root), s, fs_orig, fs_target, band, order, win_sec, speaking_only) for s in subjects]
    results = {}
    if n_procs > 1:
        with Pool(n_procs) as pool:
            for sub, X, meta in pool.imap_unordered(_process_subject, jobs):
                results[sub] = (X, meta)
                log(f"subject{sub} done: X{X.shape}, classes={np.bincount(meta['y']).tolist()}")
    else:
        for j in jobs:
            sub, X, meta = _process_subject(j)
            results[sub] = (X, meta)
            log(f"subject{sub} done: X{X.shape}")
    order_subs = sorted(results)
    X = np.concatenate([results[s][0] for s in order_subs], axis=0)
    meta = {k: np.concatenate([results[s][1][k] for s in order_subs]) for k in results[order_subs[0]][1]}
    ch_names = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "FC5", "FC1", "FC2", "FC6", "T7", "C3", "Cz", "C4",
                "T8", "CP5", "CP1", "CP2", "CP6", "P7", "P3", "Pz", "P4", "P8", "PO9", "O1", "Oz", "O2", "PO10"]
    info = dict(
        dataset="eav", fs=fs_target, n_chans=int(X.shape[1]), n_times=int(X.shape[2]), n_windows=int(X.shape[0]),
        subjects=[int(s) for s in order_subs], ch_names=ch_names, class_names=CLASS_NAMES,
        windows_per_trial=int(round(20.0 / win_sec)),
        preprocessing=dict(
            source="subject{N}/EEG/subject{N}_eeg.mat (seg: 10000x30x200 @500Hz) + _eeg_label.mat",
            resample=f"scipy.signal.resample_poly {fs_orig}->{fs_target} Hz on the 200 concatenated trials",
            bandpass=f"Butterworth order {order} {list(band)} Hz, zero-phase sosfiltfilt, fs={fs_target}",
            normalize="per-trial (20 s) per-channel z-score, applied before cutting windows",
            window=f"{win_sec} s non-overlapping ({int(win_sec*fs_target)} samples); 4 windows per 20 s trial",
            task="speaking trials only (odd rows of the 10-row one-hot label), 100 trials/subject",
            class_map="raw label rows 1,3,5,7,9 -> 0..4 = Neutral,Sadness,Anger,Happiness,Calmness",
        ),
    )
    save_cache(out_dir, X, meta, info)
    log(f"EAV cache saved to {out_dir}: X{X.shape}")
    return X.shape
