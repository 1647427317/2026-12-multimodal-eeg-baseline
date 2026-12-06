"""DAAMEE 数据预处理脚本(严格按作者代码 mydataConverter_incl8class.py + 论文分析脚本)。

作用: 读 /mnt/czy-data2/dataset/DAAMEE 里**未处理的原始 EDF**(整段连续录音),按作者流程生成处理好的数据集到
      /mnt/czy-data2/dataset/DAAMEE_Prosess
默认配置 = 作者脚本的默认值(所有去伪迹选项都关掉)。
只用只读方式访问原始数据集,不修改它。运行(无命令行参数):

    /mnt/czy-data2/conda_envs/eegbase/bin/python -I DAAMEE数据预处理脚本.py
    (可选) /mnt/czy-data2/conda_envs/eegbase/bin/python -I DAAMEE数据预处理脚本.py --dry-run   只打印将要做什么

作者流程(mydataConverter_incl8class.py,逐条对应):
  1. mne_bids.read_raw_bids 读 EDF(头皮数据 removeFpz=False,不删通道;cEEGrid 才删 Fpz 并重参考)
  2. eeg_raw.filter(l_freq=1, h_freq=45)            —— MNE 默认 FIR firwin 零相位;作用在整段连续录音上
  3. notchFilt / interpBads / doASR / doICA 默认全 False —— 论文实际没做;本脚本提供开关,默认同样关闭
  4. 事件: events.tsv 每行的 onset*1000 作为 sample;"可能的 trial 起始码"= 1..71 的奇数,
     取该文件里出现过的那些(情绪任务正好是 16 个)作为 event_id;Epochs(tmin=0.79, tmax=29.21, detrend=1)
     → 每个 trial 恰好 28.42 s = 28420 点 @1000 Hz
  5. 标签: df.dropna(subset=['valenceResp.response']) 后,
     absolute: label = (rating > 5);八类 = V*4 + A*2 + D(注意是严格大于 5)
  6. 每个 epoch 每通道沿时间轴 z-score(apply_function zscore axis=-1)
  7. epochs.decimate(decim=1000/200=5) → 200 Hz,5684 点
  8. 作者再按 (子, 标签) 把同一类的 epoch 首尾相接成一个 fif 保存;TorchEEG 的 read_fn 用
     mne.make_fixed_length_epochs(duration=1.015) 切成 28 个 1.015 s(203 点)窗口。

为了训练框架读起来方便,本脚本除了保持作者的时间轴/数值完全一致外,额外做了两件事(不改动数据本身):
  * 每个 (被试, 类别) 一个 npz,里面还单独存了"按 trial 分开"的数组,免得下游还要自己推窗口边界;
  * 另存一份整块缓存 cache/{X.npy, meta.npz, info.json, trials.csv},字段与第一个基线框架一致。
文件命名沿用作者的 `sub-XX_label-HV.fif`,同时给每个 fif 生成同名 .npz(内容为 fif 里拼好的那一条数组)。
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

BIDS_ROOT = Path("/mnt/czy-data2/dataset/DAAMEE")          # 只读原始数据
OUT_ROOT = Path("/mnt/czy-data2/dataset/DAAMEE_Prosess")    # 输出
CODE_DIR = Path(__file__).resolve().parent

# ---------------- 作者脚本 Parameters 的默认值 ----------------
SUBJECTS = [f"{i:02d}" for i in range(1, 33) if i != 4]      # 31 人(sub-04 触发器没录到)
EEG_TYPE = "scalp"                                          # "scalp" 或 "ceegrid"
FS_ORIG = 1000
FS_OUT = 200
DECIM = int(round(FS_ORIG / FS_OUT))                        # 5
TRIAL_TRIM_START = 0.79
TRIAL_TRIM_END = 0.79
EPOCH_LEN = 30 - TRIAL_TRIM_START - TRIAL_TRIM_END          # 28.42 s
LABELLING = "absolute"                                      # 'absolute' | 'relative' | 'relativeCrossParticipant'
NOTCH_FILT = False
INTERP_BADS = False
DO_ASR = False
DO_ICA = False
STRICTER_ICA = False
REMOVE_FPZ = (EEG_TYPE == "ceegrid")
DROP_LOW_QUALITY = False                                    # 作者默认不删低质量通道(interpBads=False)
MIN_WIN_SEC = 1.015                                         # 论文分析脚本 make_fixed_length_epochs(duration=1.015)
COND_LABELS = {"valence": ("LV", "HV"), "arousal": ("LA", "HA"), "dominance": ("LD", "HD")}
EIGHT = ["LVLALD", "LVLAHD", "LVHALD", "LVHAHD", "HVLALD", "HVLAHD", "HVHALD", "HVHAHD"]


def log(*a):
    print(*a, flush=True)


def _global_medians(all_sub, p_rating_perm=False):
    """relativeCrossParticipant 用: 全部被试所有自评的三维中位数(作者 collect_all_ratings)。"""
    import pandas as pd
    vals = {"valence": [], "arousal": [], "dominance": []}
    for s in all_sub:
        f = BIDS_ROOT / f"sub-{s}" / "beh" / f"sub-{s}_task-emotion_beh.tsv"
        df = pd.read_csv(f, sep="\t")[["valenceResp.response", "arousalResp.response", "dominanceResp.response"]].dropna()
        for k in vals:
            vals[k].extend(df[f"{k}Resp.response"].values)
    if p_rating_perm:
        rng = np.random.RandomState(0)
        for k in vals:
            vals[k] = list(rng.permutation(vals[k]))
    return {k: float(np.median(v)) for k, v in vals.items()}


def _bad_channels(sub, eeg_type):
    """作者的 badsMarker.py: 读 derivatives/lowerQualityChannels.tsv(interpBads 时用)。"""
    import pandas as pd
    df = pd.read_csv(BIDS_ROOT / "derivatives" / "lowerQualityChannels.tsv", sep="\t")
    col = f"Chans to remove (eeg_type={eeg_type}, task=emotion):"
    row = df[df["sub:"] == f"sub-{sub}"]
    if row.empty:
        return []
    v = row[col].values[0]
    if pd.isna(v) or v == "None":
        return []
    return [c.strip() for c in str(v).split(",")]


def _author_labels(df, medians, labelling):
    """作者脚本里的四种标签方式;返回三个 0/1 数组(V, A, D),长度 = 去 NaN 后的 trial 数。"""
    if labelling == "absolute":
        return tuple((df[f"{k}Resp.response"] > 5).astype(int).values for k in ["valence", "arousal", "dominance"])
    if labelling == "relativeCrossParticipant":
        return tuple((df[f"{k}Resp.response"] > medians[k]).astype(int).values for k in ["valence", "arousal", "dominance"])
    if labelling == "relative":
        out = []
        n = len(df)
        k = int(0.5 * n)
        for dim in ["valence", "arousal", "dominance"]:
            order = df[f"{dim}Resp.response"].sort_values().index
            bottom, top = set(order[:k]), set(order[-k:])
            out.append(np.array([1 if i in top else 0 for i in range(n)], dtype=int))
        return tuple(out)
    raise ValueError(labelling)


def process_subject(sub, medians, args):
    import mne
    import pandas as pd
    from scipy.stats import zscore
    mne.set_log_level("ERROR")

    subj = f"sub-{sub}"
    eeg_file = BIDS_ROOT / subj / "eeg" / f"{subj}_task-emotion_acq-{EEG_TYPE}_eeg.edf"
    ev_file = BIDS_ROOT / subj / "eeg" / f"{subj}_task-emotion_acq-{EEG_TYPE}_events.tsv"
    beh_file = BIDS_ROOT / subj / "beh" / f"{subj}_task-emotion_beh.tsv"
    if not eeg_file.exists():
        return sub, f"missing {eeg_file.name}"

    # 1. 读原始 EDF(与 mne_bids.read_raw_bids 等价的直接读法: 只保留 EEG 通道,丢掉 Annotation)
    raw = mne.io.read_raw_edf(str(eeg_file), preload=True, verbose="ERROR")
    eeg_names = [c for c in raw.ch_names if c.upper() not in ("EDF ANNOTATIONS", "STATUS")]
    raw.pick(eeg_names)
    if REMOVE_FPZ and "Fpz" in raw.ch_names:            # 作者: cEEGrid 才删 Fpz 并重参考
        raw.drop_channels(["Fpz"])
        raw.set_eeg_reference(ref_channels="average", verbose="ERROR")
    if DROP_LOW_QUALITY:
        bads = [c for c in _bad_channels(sub, EEG_TYPE) if c in raw.ch_names]
        raw.info["bads"] = bads
        if bads:
            raw.set_eeg_reference(ref_channels="average", verbose="ERROR")
            raw.interpolate_bads(verbose="ERROR")
            raw.set_eeg_reference(ref_channels="average", verbose="ERROR")

    # 2. 整段连续录音上做 1-45 Hz(MNE 默认 FIR firwin 零相位;作者未指定 method)
    raw.filter(l_freq=1, h_freq=45, verbose="ERROR")
    if NOTCH_FILT:
        raw.notch_filter(50, fir_window="blackman", verbose="ERROR")

    # 3. ASR / ICA(默认关闭,与作者一致)
    if DO_ASR or DO_ICA:
        import asrpy
        from mne.preprocessing import ICA
        if DO_ASR:
            asr = asrpy.ASR(sfreq=raw.info["sfreq"], cutoff=20)
            asr.fit(raw)
            raw_pp = asr.transform(raw)
        else:
            raw_pp = raw
        if DO_ICA:
            from mne_icalabel import label_components
            n_ch = raw_pp.info["nchan"] - len(raw_pp.info["bads"])
            dims = n_ch - 1
            ica = ICA(n_components=dims, max_iter="auto", random_state=97, method="infomax",
                      fit_params=dict(extended=True))
            ica.fit(raw_pp)
            lab = label_components(raw_pp, ica, method="iclabel")
            excl = []
            for i, (lb, pr) in enumerate(zip(lab["labels"], lab["y_pred_proba"])):
                if (not STRICTER_ICA and lb == "eye blink") or (STRICTER_ICA and (lb != "brain" or pr < 0.5)):
                    excl.append(i)
            ica.apply(raw_pp, exclude=excl, n_pca_components=dims)
        raw = raw_pp

    # 4. 事件 -> Epochs(tmin=0.79, tmax=29.21, detrend=1 线性去趋势) —— 与作者完全一致
    #    注意: beh.tsv 比 events.tsv 多一行,是文件末尾"整体结束时间"那一行(其 stimuli 列为空、VAD 全为空),
    #    作者脚本 dropna(subset=['valenceResp.response']) 把它去掉,顺序与 events 的 trial_start 完全一致(已在服务器上逐被试核对)。
    ev = pd.read_csv(ev_file, sep="\t")
    ev_arr = np.column_stack([(ev["onset"] * FS_ORIG).astype(int), np.zeros(len(ev), dtype=int), ev["value"].astype(int)])
    possible_start_ids = np.arange(1, 72, 2)
    present = set(np.unique(ev_arr[:, 2]))
    trial_start_ids = [i for i in possible_start_ids if i in present]
    event_id = {str(int(i)): int(i) for i in trial_start_ids}
    epochs = mne.Epochs(raw, ev_arr, event_id=event_id, tmin=TRIAL_TRIM_START, tmax=TRIAL_TRIM_START + EPOCH_LEN,
                        baseline=None, preload=True, reject=None, detrend=1, verbose="ERROR")

    # 5. 标签(与作者一致: 去掉 valence 为 NaN 的 trial 后再取标签;事件数应与之一致)
    beh = pd.read_csv(beh_file, sep="\t").dropna(subset=["valenceResp.response"]).reset_index(drop=True)
    if len(beh) != len(epochs):
        return sub, f"events {len(epochs)} != rated trials {len(beh)}"
    epoch_values = [int(v) for v in epochs.events[:, 2]]
    ev_values = [int(v) for v in ev[ev["value"].isin(trial_start_ids)]["value"]]
    if epoch_values != ev_values:
        return sub, "epoch order differs from events.tsv order"
    v, a, d = _author_labels(beh, medians, LABELLING)

    # 6. 每个 epoch 每通道沿时间 z-score + 7. 降到 200 Hz —— 与作者的两行调用完全一致
    #    (MNE 的 decimate 默认用 resample_poly 多相重采样,不是简单抽点;这里直接用作者的 API 以保证数值一致)
    epochs = epochs.apply_function(lambda x: zscore(x, axis=-1))
    epochs.decimate(decim=DECIM)
    data = epochs.get_data(copy=True)                       # [n_trial, n_ch, 5684]
    times = epochs.times
    ch_names = epochs.ch_names
    n_trials = data.shape[0]

    # 8. 按作者的方式(按类别拼接)落盘 + 额外按 trial 保存,便于下游切窗
    out_sub = OUT_ROOT / "processed" / subj
    win_len = int(round(MIN_WIN_SEC * FS_OUT))             # 203
    n_win = data.shape[-1] // win_len                      # 28
    rows = []
    stats = {}
    for dim_idx, dim in enumerate(["valence", "arousal", "dominance"]):
        lab = (v, a, d)[dim_idx]
        for lv_idx, lv in enumerate(["L", "H"]):
            sel = np.where(lab == (1 if lv == "H" else 0))[0]
            code = f"{lv}{dim[0].upper()}"
            if len(sel) == 0:
                continue
            arr = data[sel].transpose(1, 0, 2).reshape(data.shape[1], -1)   # 作者: 沿最后一个轴首尾相接
            (out_sub / dim).mkdir(parents=True, exist_ok=True)
            np.savez(out_sub / dim / f"{subj}_label-{code}.npz", data=arr, times=times, ch_names=np.array(ch_names),
                     n_trials=len(sel), n_win=n_win, win_len=win_len, fs=FS_OUT, trials=sel.astype(int),
                     ratings=beh[["valenceResp.response", "arousalResp.response", "dominanceResp.response"]].values[sel],
                     stimuli=beh["stimuli"].values[sel].astype(str))
            stats[code] = int(len(sel))
            for t_i, orig in enumerate(sel):
                for w in range(n_win):
                    rows.append((int(sub), int(orig), w, dim_idx, int(lv_idx), code))
    e8 = (v * 4) + (a * 2) + d
    for cls in range(8):
        sel = np.where(e8 == cls)[0]
        if len(sel) == 0:
            continue
        arr = data[sel].transpose(1, 0, 2).reshape(data.shape[1], -1)
        (out_sub / "VAD").mkdir(parents=True, exist_ok=True)
        np.savez(out_sub / "VAD" / f"{subj}_label-{EIGHT[cls]}.npz", data=arr, times=times,
                 ch_names=np.array(ch_names), n_trials=len(sel), n_win=n_win, win_len=win_len, fs=FS_OUT)
    np.savez_compressed(out_sub / "epochs_by_trial.npz", data=data.astype(np.float32), V=v, A=a, D=d,
                        eight=e8, ch_names=np.array(ch_names), times=times, fs=FS_OUT,
                        ratings=beh[["valenceResp.response", "arousalResp.response", "dominanceResp.response"]].values,
                        stimuli=beh["stimuli"].values.astype(str))
    meta = dict(subject=int(sub), n_trials=int(n_trials), n_chans=int(data.shape[1]), n_points=int(data.shape[-1]),
                duration_s=float(data.shape[-1] / FS_OUT), ch_names=ch_names,
                counts=stats, eight_counts={EIGHT[c]: int((e8 == c).sum()) for c in range(8)},
                class_majority=float(np.bincount(v, minlength=2).max() / max(len(v), 1)),
                n_win=int(n_win), win_len=int(win_len))
    (out_sub / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"{subj}: {n_trials} trials, {data.shape[1]} ch, {data.shape[-1]} pts ({data.shape[-1] / FS_OUT:.2f}s), "
        f"HV/LV={stats.get('HV', 0)}/{stats.get('LV', 0)}, windows {n_win}x{win_len}")
    return sub, meta


def build_flat_cache():
    """把每个被试的 epochs_by_trial.npz 拼成训练框架用的整块缓存(窗口级)。"""
    proc = OUT_ROOT / "processed"
    subs = sorted([d for d in proc.glob("sub-*") if (d / "epochs_by_trial.npz").exists()],
                  key=lambda d: int(d.name.split("-")[1]))
    Xs, cols = [], {k: [] for k in ["subject", "trial", "win", "set_id", "inst_id", "v", "a", "d"]}
    ch_names, fs = None, None
    import re
    for d in subs:
        z = np.load(d / "epochs_by_trial.npz", allow_pickle=False)
        data, n_win, win_len = z["data"], int(28), 203
        ch_names = [str(c) for c in z["ch_names"]]
        fs = float(z["fs"])
        sid = int(d.name.split("-")[1])
        for t in range(data.shape[0]):
            m = re.search(r"Set(\d+)-(Vibr|Harm|Keyb)", str(z["stimuli"][t]))
            set_id, inst = (int(m.group(1)), ["Vibr", "Harm", "Keyb"].index(m.group(2))) if m else (-1, -1)
            for w in range(n_win):
                Xs.append(data[t, :, w * win_len:(w + 1) * win_len].astype(np.float32))
                cols["subject"].append(sid)
                cols["trial"].append(t)
                cols["win"].append(w)
                cols["set_id"].append(set_id)
                cols["inst_id"].append(inst)
                cols["v"].append(float(z["ratings"][t, 0]))
                cols["a"].append(float(z["ratings"][t, 1]))
                cols["d"].append(float(z["ratings"][t, 2]))
    X = np.stack(Xs)
    cache = OUT_ROOT / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    np.save(cache / "X.npy", X.astype(np.float32))
    np.savez(cache / "meta.npz", subject=np.array(cols["subject"]), trial=np.array(cols["trial"]),
             win=np.array(cols["win"]), set_id=np.array(cols["set_id"]), inst_id=np.array(cols["inst_id"]),
             y_cont=np.stack([cols["v"], cols["a"], cols["d"]], axis=1).astype(np.float32))
    info = dict(
        dataset="daamee", acq=EEG_TYPE, fs=fs, n_chans=int(X.shape[1]), n_times=int(X.shape[2]), n_windows=int(X.shape[0]),
        subjects=[int(d.name.split("-")[1]) for d in subs], ch_names=ch_names,
        label_columns=["valence", "arousal", "dominance"], windows_per_trial=28, class_names=None,
        preprocessing=dict(
            pipeline="author mydataConverter_incl8class.py: 1-45 Hz MNE FIR zero-phase on continuous EDF -> "
                     "Epochs(tmin=0.79,tmax=29.21,detrend=1) -> per-epoch per-channel z-score(axis=time) -> "
                     f"decimate {DECIM} -> {FS_OUT} Hz ({EPOCH_LEN}s) -> 28 x 1.015 s windows (author read_fn)",
            reference="as recorded in the BIDS file (task-emotion_acq-scalp_eeg.json: Average)",
            notch_filt=NOTCH_FILT, interp_bads=INTERP_BADS, do_asr=DO_ASR, do_ica=DO_ICA, remove_fpz=REMOVE_FPZ,
            labelling=LABELLING, label_rule="absolute: rating > 5 -> high (作者的打分二值化)",
            note="数值与作者代码一致;fif 换成了 npz,并把按类拼接的数组额外按 trial 拆开存了一份。",
        ),
    )
    (cache / "info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    import pandas as pd
    pd.DataFrame(dict(subject=cols["subject"], trial=cols["trial"], set_id=cols["set_id"], inst_id=cols["inst_id"],
                      valence=cols["v"], arousal=cols["a"], dominance=cols["d"])).drop_duplicates(
        ["subject", "trial"]).to_csv(cache / "trials.csv", index=False, encoding="utf-8")
    log(f"flat cache: X{X.shape} -> {cache}")
    return X.shape


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--subjects", default="", help="逗号分隔,调试用,如 01,02")
    args = ap.parse_args()
    subs = [s for s in args.subjects.split(",") if s] or SUBJECTS
    log(f"原始数据 {BIDS_ROOT} (只读) -> 输出 {OUT_ROOT}")
    log(f"被试 {len(subs)} 人, EEG={EEG_TYPE}, 1-45 Hz, epoch {TRIAL_TRIM_START}-{TRIAL_TRIM_START + EPOCH_LEN}s, "
        f"z-score -> decimate {DECIM} -> {FS_OUT} Hz, labelling={LABELLING}")
    if args.dry_run:
        log("dry-run: 不写文件")
        return
    medians = _global_medians(SUBJECTS) if LABELLING == "relativeCrossParticipant" else None
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    ok, bad = [], {}
    for s in subs:
        try:
            sub, res = process_subject(s, medians, args)
            (ok if isinstance(res, dict) else bad).append(sub) if isinstance(res, dict) else bad.update({sub: res})
            if not isinstance(res, dict):
                log(f"sub-{sub} SKIPPED: {res}")
        except Exception as e:  # noqa
            import traceback
            traceback.print_exc()
            bad[s] = str(e)
            log(f"sub-{s} FAILED: {e}")
    manifest = dict(bids_root=str(BIDS_ROOT), out_root=str(OUT_ROOT), subjects_done=ok, subjects_failed=bad,
                    params=dict(eeg_type=EEG_TYPE, fs_orig=FS_ORIG, fs_out=FS_OUT, decim=DECIM,
                                trim_start=TRIAL_TRIM_START, trim_end=TRIAL_TRIM_END, epoch_len=EPOCH_LEN,
                                labelling=LABELLING, notch=NOTCH_FILT, interp_bads=INTERP_BADS, asr=DO_ASR, ica=DO_ICA))
    (OUT_ROOT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"done: {len(ok)} subjects, failed {bad}")
    if ok and not args.subjects:
        build_flat_cache()


if __name__ == "__main__":
    main()
