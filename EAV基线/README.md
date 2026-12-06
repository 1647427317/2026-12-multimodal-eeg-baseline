# EAV EEG 基线框架(EEGNet / DAEST 主干,波形直接输入)

服务器路径: `/mnt/czy-data2/EAV基线/`  原始数据(只读): `/mnt/czy-data2/dataset/EAV`
Python 环境: `/mnt/czy-data2/conda_envs/eegbase`(Python 3.10 + torch 2.4.1+cu121,依赖见 `environment.yml` / `requirements_freeze.txt`)

框架代码与 `DAAMEE_基线/` 完全相同,运行方式、输出文件、早停规则、调度规则、扩展方法见 `DAAMEE_基线/README.md` 第 1、2、5、6、7 节。这里只写 EAV 特有的内容。

## 1. 怎么跑

```bash
cd /mnt/czy-data2/EAV基线
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_EEGNet_LOSO.py      # EEGNet + 留一被试(42 折)
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_EEGNet_split73.py   # EEGNet + EAV 官方 7:3(逐被试 42 个模型)
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_DAEST_LOSO.py
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_DAEST_split73.py
```

## 2. 数据与预处理(缓存 cache/eav_v1)

EAV(Kim et al., Sci Data 2024):42 人,30 导 EEG(500 Hz 原始),每人 200 个 trial × 20 s(5 种情绪 × 听/说 × 20 次)。
按官方做法只用 **speaking** 任务(音频只录了 speaking),每人 100 个 trial,每个 trial 切 4 个 5 s 窗口 → 每人 400 窗口,共 **16,800** 窗口 `[30, 500]`(100 Hz × 5 s)。
类别重编码为 0..4 = Neutral / Sadness / Anger / Happiness / Calmness(原始 label 为 10 行 one-hot,奇数行是 speaking)。每人每类 80 窗口,完全平衡。

流水线(`eegbase/data/eav.py`):`resample_poly` 500→100 Hz → Butterworth 5 阶 0.5–45 Hz 零相位带通 → 每个 20 s trial 每通道 z-score → 切窗。
**与官方 `Dataload_eeg.py` 的差异**:(1) 官方用因果 `sosfilt`,这里用零相位 `sosfiltfilt`;(2) 官方不做标准化,这里按 trial 做通道 z-score(与 DAAMEE 流水线一致)。
**缓存来源与验证**(2026-12-04):最初是在本机用同一份 `eav.py` 生成后上传的(当时服务器上原始数据还没传完)。
原始 EDF/mat 现已全部上传(`/mnt/czy-data2/dataset/EAV`,84 个文件 18.3 GB),并做了两项核对:
1. 服务器与本机的 84 个 `.mat` **MD5 全部一致**;
2. 在服务器上抽 4 个被试(sub-01/02/17/42,共 1600 窗)重建缓存,与上传的 `eav_v1` 逐元素比对:
   **窗口顺序完全一致,标签完全一致,数值最大绝对差 2.4e-7**(32 位浮点的重采样末位差,可忽略)。

所以 `cache/eav_v1` 等价于"在服务器上用原始数据现算"。需要全量重建时运行 `build_cache.py`(输出到 `cache/eav_v1_rebuilt`)。
**Audio(354 MB × 42)与 Video 目前只在本机、没有上传服务器**,现有 EAV 实验只用了 EEG 一个模态。

## 3. 划分协议

| 协议 | 折数 | 说明 |
|---|---|---|
| `loso` | 42 | 1 人测试;其余 41 人里随机 4 人做验证(早停用),37 人训练 |
| `split73` | 42(逐被试) | **与官方完全相同的测试集**:每类 20 个 trial 按录制顺序,前 14 个 trial(56 窗口)训练、后 6 个 trial(24 窗口)测试 → 每人测试 120 窗口(每类 24) |

官方 `EAVDataSplit.get_split(h_idx=56)` 是**每类**取前 56 个窗口训练、后 24 个测试(不是整体前 280 / 后 120)。官方没有验证集、固定轮数训练;
这里为了能按精度早停又不偷看测试集,从每类训练部分的尾部再划 3 个 trial(12 窗口)做验证集,所以每人训练 220 窗口(11 trial/类)、验证 60、测试 120。

## 4. 模型

- EEGNet:F1=8, D=2, F2=16, dropout 0.5, 时间核 50 点(0.5 s)、可分离核 12。(官方 PyTorch 版用的是 `kernLength=300, D=8, F2=64, lr=1e-5`,想对齐官方请改 `model=` 与 `optim=`。)
- DAEST 主干:按 100 Hz 缩放(`timeFilterLen=24`, `dilation=(1,2,5,10)`, `seg_att=12`),其余同 DAAMEE 项目。端到端监督训练。
- 5 类随机水平 20%(各类均衡)。官方基线(被试内 70/30,EEGNet 类 CNN)约 60%(论文表 4),可作参照,但官方固定轮数且无验证集,不能直接比。
