"""DAAMEE (Winnard et al., J. Neural Eng. 23:046057, 2026; Zenodo 16738766 v1.0.0) 的 EEG 预处理 -> 缓存。

按论文 3.x 节的流水线(顺序严格对应):
  共同平均参考(CAR) -> 1-45 Hz FIR 零相位带通(MNE 默认 firwin) -> 按 trial 取 28.42 s epoch
  (trial_start 之后 0.79 s 开始,首尾各留 0.79 s 缓冲;精确起止为按论文数字推断) + 线性去趋势
  -> 每个 epoch 每个通道 z-score -> 降到 200 Hz -> 切成 28 个不重叠的 1.015 s(203 点)窗口。
每个被试 16 个 trial(1 个练习曲 + 15 个正式曲,默认全部保留,与论文一致)。
EEG 时间零点: events.tsv 的 trial_start = 音乐起点(触发信号走音频声道);events 与 beh.tsv 的时间差是
两台设备时钟零点不同,这里完全不使用 beh 的时间,只用 beh 的 stimuli / VAD 自评。
标签:  beh.tsv 的 valenceResp / arousalResp / dominanceResp.response (0-10 连续),缓存里保留连续值 y_cont[N,3],
       二值化(默认阈值 5.0,>= 5 为高)在训练时由 CFG 决定。
"""
import re
from pathlib import Path

import numpy as np

INSTRUMENTS = ["Vibr", "Harm", "Keyb"]


def _parse_stim(s):
    """'Group A2/P01/Set04-Keyb with Gain Applied.wav' -> (group_str, set_id, inst_id)"""
    m = re.search(r"Group\s*([AB]\d*)/.*?Set(\d+)-(Vibr|Harm|Keyb)", str(s))
    if not m:
        return "?", -1, -1
    return m.group(1), int(m.group(2)), INSTRUMENTS.index(m.group(3))


def _process_subject(args):
    raw_root, sub_name, acq, p = args
    import mne
    import pandas as pd
    from scipy.signal import detrend, resample_poly

    mne.set_log_level("ERROR")
    root = Path(raw_root)
    eeg_dir = root / sub_name / "eeg"
    stem = f"{sub_name}_task-emotion_acq-{acq}"
    edf = eeg_dir / f"{stem}_eeg.edf"
    if not edf.exists():
        return sub_name, None, f"missing {edf.name}"

    ch_tsv = pd.read_csv(eeg_dir / f"{stem}_channels.tsv", sep="\t", encoding="utf-8-sig")
    eeg_names = [n for n, t in zip(ch_tsv["name"], ch_tsv["type"]) if str(t).upper() == "EEG"]
    ev = pd.read_csv(eeg_dir / f"{stem}_events.tsv", sep="\t")
    ev = ev[ev["significance"] == "trial_start"].reset_index(drop=True)
    beh = pd.read_csv(root / sub_name / "beh" / f"{sub_name}_task-emotion_beh.tsv", sep="\t")
    beh = beh[beh["stimuli"].notna()].reset_index(drop=True)
    if len(ev) != len(beh):
        return sub_name, None, f"events({len(ev)}) != beh({len(beh)})"

    raw = mne.io.read_raw_edf(str(edf), preload=True, verbose="ERROR")
    raw.pick(eeg_names)
    fs = raw.info["sfreq"]
    assert abs(fs - p["fs_orig"]) < 1e-6, fs
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    raw.filter(p["band"][0], p["band"][1], method="fir", phase="zero", fir_design="firwin", verbose="ERROR")
    data = raw.get_data()                                              # (C, n_samples) 单位 V
    n_ep = int(round(p["epoch_sec"] * fs))
    win_len = int(round(p["win_sec"] * p["fs_target"]))
    down = int(round(fs / p["fs_target"]))

    Xs, meta = [], {k: [] for k in ["subject", "trial", "win", "set_id", "inst_id", "onset"]}
    yc, groups = [], []
    for ti in range(len(ev)):
        if (not p["include_practice"]) and ti == 0:
            continue
        s0 = int(round((float(ev.loc[ti, "onset"]) + p["buffer_sec"]) * fs))
        if s0 + n_ep > data.shape[1]:
            return sub_name, None, f"trial {ti} out of range"
        seg = detrend(data[:, s0:s0 + n_ep], axis=1, type="linear")
        seg = (seg - seg.mean(axis=1, keepdims=True)) / (seg.std(axis=1, keepdims=True) + 1e-12)
        seg = resample_poly(seg, up=1, down=down, axis=1)              # (C, 5684)
        n_win = seg.shape[1] // win_len
        grp, set_id, inst_id = _parse_stim(beh.loc[ti, "stimuli"])
        vad = [float(beh.loc[ti, "valenceResp.response"]) if pd.notna(beh.loc[ti, "valenceResp.response"]) else np.nan,
               float(beh.loc[ti, "arousalResp.response"]) if pd.notna(beh.loc[ti, "arousalResp.response"]) else np.nan,
               float(beh.loc[ti, "dominanceResp.response"]) if pd.notna(beh.loc[ti, "dominanceResp.response"]) else np.nan]
        for j in range(n_win):
            Xs.append(seg[:, j * win_len:(j + 1) * win_len].astype(np.float32))
            meta["subject"].append(int(sub_name.split("-")[1]))
            meta["trial"].append(ti)
            meta["win"].append(j)
            meta["set_id"].append(set_id)
            meta["inst_id"].append(inst_id)
            meta["onset"].append(float(ev.loc[ti, "onset"]) + p["buffer_sec"] + j * p["win_sec"])
            yc.append(vad)
            groups.append(grp)
    out = {k: np.array(v) for k, v in meta.items()}
    out["y_cont"] = np.array(yc, dtype=np.float32)                     # (N, 3) = V, A, D
    out["group"] = np.array(groups)                                    # 'A1'/'A2'/'B1'... 字符串
    return sub_name, (np.stack(Xs), out, eeg_names), "ok"


def build_daamee_cache(raw_root, out_dir, acq="scalp", fs_orig=1000, fs_target=200, band=(1.0, 45.0),
                       epoch_sec=28.42, buffer_sec=0.79, win_sec=1.015, include_practice=True,
                       n_procs=8, log=print):
    from multiprocessing import Pool
    from .cache import save_cache

    raw_root = Path(raw_root)
    subs = sorted(d.name for d in raw_root.iterdir() if d.is_dir() and re.fullmatch(r"sub-\d+", d.name))
    p = dict(fs_orig=fs_orig, fs_target=fs_target, band=tuple(band), epoch_sec=epoch_sec, buffer_sec=buffer_sec,
             win_sec=win_sec, include_practice=include_practice)
    jobs = [(str(raw_root), s, acq, p) for s in subs]
    results, skipped = {}, {}
    with Pool(n_procs) as pool:
        for sub_name, res, msg in pool.imap_unordered(_process_subject, jobs):
            if res is None:
                skipped[sub_name] = msg
                log(f"{sub_name} SKIPPED: {msg}")
            else:
                results[sub_name] = res
                log(f"{sub_name} done: X{res[0].shape}")
    order = sorted(results)
    X = np.concatenate([results[s][0] for s in order], axis=0)
    keys = results[order[0]][1].keys()
    meta = {k: np.concatenate([results[s][1][k] for s in order]) for k in keys}
    ch_names = results[order[0]][2]
    # 全部被试通道一致性检查
    for s in order:
        assert results[s][2] == ch_names, f"{s} channel list differs"
    info = dict(
        dataset="daamee", acq=acq, fs=fs_target, n_chans=int(X.shape[1]), n_times=int(X.shape[2]),
        n_windows=int(X.shape[0]), subjects=[int(s.split("-")[1]) for s in order], skipped=skipped,
        ch_names=ch_names, label_columns=["valence", "arousal", "dominance"], windows_per_trial=int(X.shape[0] // max(1, len(np.unique(meta["subject"] * 100 + meta["trial"])))),
        preprocessing=dict(
            source=f"sub-XX/eeg/sub-XX_task-emotion_acq-{acq}_eeg.edf, events.tsv(trial_start), beh.tsv(stimuli, VAD)",
            reference="common average reference (MNE set_eeg_reference('average'))",
            bandpass=f"MNE FIR firwin zero-phase {list(band)} Hz on the continuous recording",
            epoch=f"trial_start+{buffer_sec}s .. +{buffer_sec + epoch_sec}s ({epoch_sec} s), linear detrend",
            normalize="per-epoch per-channel z-score (before downsampling)",
            resample=f"scipy resample_poly {fs_orig}->{fs_target} Hz",
            window=f"{win_sec} s non-overlapping ({int(round(win_sec*fs_target))} samples), 28 per trial",
            include_practice=include_practice,
            note="epoch start/end are inferred from the paper numbers (28.42 s with 0.79 s buffers).",
        ),
    )
    save_cache(out_dir, X, meta, info)
    # 同时存一份可读的 trial 表,便于以后做音频分支 / 按曲目分组
    import pandas as pd
    df = pd.DataFrame({k: meta[k] for k in ["subject", "trial", "set_id", "inst_id", "group"]})
    df["valence"], df["arousal"], df["dominance"] = meta["y_cont"][:, 0], meta["y_cont"][:, 1], meta["y_cont"][:, 2]
    df = df.drop_duplicates(["subject", "trial"]).reset_index(drop=True)
    df.to_csv(Path(out_dir) / "trials.csv", index=False, encoding="utf-8")
    log(f"DAAMEE cache saved to {out_dir}: X{X.shape}, subjects={len(order)}, skipped={skipped}")
    return X.shape
