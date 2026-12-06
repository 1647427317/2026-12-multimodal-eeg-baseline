"""对比两套 DAAMEE 流水线在**同一批窗口**上的数值差异(证明"作者流水线"和"自建流水线"到底差多少)。

用法(服务器):
    /mnt/czy-data2/conda_envs/eegbase/bin/python -I compare_pipelines.py
输出:
    1) 窗口形状、被试数、标签翻转率(>5 与 >=5 的差别)
    2) 同一 (被试, trial, 窗口) 上两套数据的相关系数 / 均方根差(逐通道)
    3) 用同一模型、同一划分、同一权重初始化,只换数据,看测试精度差多少(可选, --train)

两套缓存的窗口顺序一致(都是 被试升序 → trial 升序 → 窗口升序,16 trial × 28 窗),所以可以按行号直接对齐;
脚本会用 meta 的 (subject, trial, win) 三元组做一次显式校验,不一致就报错。
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eegbase.data.cache import load_cache  # noqa: E402

A = "/mnt/czy-data2/DAAMEE_基线/cache/daamee_scalp_v1"          # 自建(显式 CAR, 阈值 >=5)
B = "/mnt/czy-data2/dataset/DAAMEE_Prosess/cache"                # 作者代码(无额外参考, 阈值 >5)


def align():
    Xa, ma, ia = load_cache(A, mmap=True)
    Xb, mb, ib = load_cache(B, mmap=True)
    ka = list(zip(ma["subject"].tolist(), ma["trial"].tolist(), ma["win"].tolist()))
    kb = list(zip(mb["subject"].tolist(), mb["trial"].tolist(), mb["win"].tolist()))
    if ka != kb:
        raise SystemExit("窗口顺序不一致,不能按行对齐")
    return Xa, ma, ia, Xb, mb, ib


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", action="store_true", help="额外跑一组同设置训练对比(耗时长)")
    ap.add_argument("--n", type=int, default=4000, help="抽样比对多少窗口")
    args = ap.parse_args()
    Xa, ma, ia, Xb, mb, ib = align()
    print(f"自建流水线: X{Xa.shape}  fs={ia['fs']}  ch={ia['n_chans']}")
    print(f"作者流水线: X{Xb.shape}  fs={ib['fs']}  ch={ib['n_chans']}")
    rng = np.random.RandomState(0)
    idx = rng.choice(len(Xa), size=min(args.n, len(Xa)), replace=False)
    a = np.asarray(Xa[np.sort(idx)], dtype=np.float64)
    b = np.asarray(Xb[np.sort(idx)], dtype=np.float64)
    ra = a.reshape(len(a), -1)
    rb = b.reshape(len(b), -1)
    corr = np.mean([np.corrcoef(x, y)[0, 1] for x, y in zip(ra, rb)])
    rms = float(np.sqrt(np.mean((ra - rb) ** 2)))
    print(f"抽样 {len(idx)} 窗: 平均逐窗相关系数 {corr:.4f}, 均方根差 {rms:.4f}, 幅度(std) {ra.std():.4f}")
    va, vb = ma["y_cont"][:, 0], mb["y_cont"][:, 0]
    ya, yb = (va >= 5.0).astype(int), (vb > 5.0).astype(int)
    print(f"标签: >=5 时高档占比 {ya.mean():.4f}, >5 时 {yb.mean():.4f}, 翻转窗口 {int((ya != yb).sum())} / {len(ya)}")
    if args.train:
        print("--train 未实现: 直接跑两边的 train_baseline_*_LOSO.py,再用 collect_results.py 对比即可。")


if __name__ == "__main__":
    main()
