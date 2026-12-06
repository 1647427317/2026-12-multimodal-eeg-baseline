"""把 DAAMEE 原始 EDF 按论文流水线预处理成缓存(只读原始数据,不改动数据集目录)。

运行:  python build_cache.py          (无命令行参数)
输出:  cache/daamee_scalp_v1/{X.npy, meta.npz, info.json, trials.csv}
流水线(论文): 共同平均参考 -> 1-45 Hz FIR 零相位 -> 取 28.42 s epoch + 线性去趋势 -> 每通道 z-score
              -> 降到 200 Hz -> 28 个不重叠 1.015 s(203 点)窗口。详见 eegbase/data/daamee.py 文档字符串。
"""
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

RAW_ROOT = "/mnt/czy-data2/dataset/DAAMEE"            # 只读
OUT_DIR = PROJECT_DIR / "cache" / "daamee_scalp_v1"
ACQ = "scalp"                                          # "scalp"(32 导头皮) 或 "ceegrid"(耳周 21 导)
N_PROCS = 8                                            # 并行读 EDF 的进程数

if __name__ == "__main__":
    from eegbase.data.daamee import build_daamee_cache
    build_daamee_cache(RAW_ROOT, OUT_DIR, acq=ACQ, fs_orig=1000, fs_target=200, band=(1.0, 45.0),
                       epoch_sec=28.42, buffer_sec=0.79, win_sec=1.015, include_practice=True,
                       n_procs=N_PROCS, log=lambda *a: print(*a, flush=True))
