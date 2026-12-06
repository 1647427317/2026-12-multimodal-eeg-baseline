"""把 EAV 原始 .mat 预处理成缓存(只读原始数据)。

说明: 本次实验使用的缓存 cache/eav_v1 是在本机用同一份 eegbase/data/eav.py 生成后上传的
(服务器上的原始数据集当时还没传完,原始 EEG 有 18 GB)。原始数据传完后,运行本脚本可在服务器上重新生成
cache/eav_v1_rebuilt,并与 eav_v1 逐元素比对(见 verify_cache.py)。
"""
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

RAW_ROOT = "/mnt/czy-data2/dataset/EAV"                # 只读
OUT_DIR = PROJECT_DIR / "cache" / "eav_v1_rebuilt"
N_PROCS = 4

if __name__ == "__main__":
    from eegbase.data.eav import build_eav_cache
    build_eav_cache(RAW_ROOT, OUT_DIR, fs_orig=500, fs_target=100, band=(0.5, 45.0), order=5, win_sec=5.0,
                    speaking_only=True, n_procs=N_PROCS, log=lambda *a: print(*a, flush=True))
