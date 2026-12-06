# DAAMEE EEG 基线框架(EEGNet / DAEST 主干,波形直接输入)

服务器路径: `/mnt/czy-data2/DAAMEE_基线/`  原始数据(只读): `/mnt/czy-data2/dataset/DAAMEE`
Python 环境(miniconda 前缀环境): `/mnt/czy-data2/conda_envs/eegbase`(Python 3.10 + torch 2.4.1+cu121,依赖清单见 `environment.yml` / `requirements_freeze.txt`)

## 1. 怎么跑(不需要任何命令行参数)

```bash
cd /mnt/czy-data2/DAAMEE_基线
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_EEGNet_LOSO.py       # EEGNet + 留一被试
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_EEGNet_split73.py    # EEGNet + EAV 式 7:3
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_DAEST_LOSO.py        # DAEST 主干 + 留一被试
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_DAEST_split73.py     # DAEST 主干 + EAV 式 7:3
```

**所有超参数都写在每个脚本顶部的 `CFG` 里**(数据 / 协议 / 模型 / 损失 / 优化器 / 早停 / 并行调度),命令行不放任何超参数。
想做新实验:复制一个脚本,改 `exp_name` 和 `CFG` 即可。冒烟测试: 把 `debug=dict(enabled=True ...)` 打开(只跑前两折、每折 3 轮)。

## 2. 目录结构

```
DAAMEE_基线/
  train_baseline_*.py        4 个入口脚本(超参数都在里面)
  build_cache.py             原始 EDF -> 预处理缓存(论文流水线)
  eegbase/                   框架代码(与 EAV基线/eegbase 完全相同)
    data/{daamee.py,eav.py,cache.py,dataset.py,splits.py}   预处理 / 缓存 / 标签 / 划分协议
    models/{eegnet.py,daest.py}                              主干(在 models/__init__.py 注册)
    losses.py   metrics.py   trainer.py                      损失注册表 / 指标 / 单折训练器(早停)
    runner.py   sysmon.py    fold_worker.py                  多进程调度(显存/内存准入)
    aggregate.py plotting.py                                 汇总 + 作图
  cache/daamee_scalp_v1/     X.npy [13888,32,203] meta.npz info.json trials.csv
  runs/<日期时间>_<实验名>/   每次实验一个目录(见第 5 节)
```

## 3. 数据与预处理(缓存 cache/daamee_scalp_v1)

按论文(Winnard et al. 2026, J. Neural Eng. 23:046057)的流水线,由 `eegbase/data/daamee.py` 实现:
共同平均参考 → 1–45 Hz FIR 零相位带通(MNE 默认 firwin)→ 取 trial_start 之后 0.79 s 起的 28.42 s epoch + 线性去趋势
→ 每个 epoch 每个通道 z-score → 降到 200 Hz → 切 28 个不重叠 1.015 s(203 点)窗口。
每人 16 个 trial(含 1 个练习曲)× 28 = 448 窗口,31 人共 **13,888** 个窗口,形状 `[32 通道, 203 点]`(32 通道含 M1/M2/Fpz)。
epoch 精确起止是按论文数字(28.42 s、首尾各 0.79 s)推断的;未做 ICA / 坏道插值(论文没写)。

标签: `beh.tsv` 的 VAD 三维连续自评(0–10)原样存进缓存(`meta.npz: y_cont`)。训练时由 `CFG["data"]["label"]` 选维度(默认 valence),
`label_threshold=5.0`:≥5 为高(1)、<5 为低(0)。缓存里还有 `set_id / inst_id / group`(曲目与乐器),后续做音频分支 / 按曲目分组划分可直接用,
`trials.csv` 是同一信息的可读版本。

## 4. 划分协议(`eegbase/data/splits.py`)

| 协议 | 折数 | 每折 |
|---|---|---|
| `loso` | 31 | 1 个被试测试;其余被试里随机 3 人做验证集(早停用,按折种子固定),其余训练 |
| `split73` | 31(逐被试单独训练) | **EAV 官方式**:每个被试内,每个类别的 trial 按录制顺序排好,前 70% 的 trial 训练、其余测试;在 trial 边界切,同一 trial 的 28 个窗口不会跨集合 |

关于 `split73`:EAV 官方代码 `EAVDataSplit.get_split(h_idx=56)` 实际是"**每个类别**前 56 个窗口训练、后 24 个测试"(每类 80 个窗口 = 20 个 trial × 4 窗口,56 = 14 个 trial × 4),
不是"整体按时间先 280 后 120"(论文正文的说法容易让人这么理解)。这里把同样的逻辑搬到 DAAMEE:对 valence 高/低两类分别做"前 70% trial 训练"。
每类 trial 数 n 的训练数为 `round(0.7n)`,且至少各留 1 个 trial 给训练/测试。
官方没有验证集;为了能按精度早停又不偷看测试集,从训练部分尾部划 20% 的 trial(每类至少 1 个,前提是该类训练 trial ≥ 3)做验证集。

⚠ DAAMEE 的 valence 二值标签在被试内很不平衡:有的被试 16 个 trial 全部是"高"(如 sub-02),此时该折的测试集只有一个类,准确率等于"猜多数类"的比例,
Macro-F1 无意义。汇总表里每折都给了 `majority_baseline`,解读时请对照;`report.md` 里也列出了这些折。

## 5. 一次实验产出的内容(`runs/<日期时间>_<实验名>/`)

| 文件 | 内容 |
|---|---|
| `config.json` / `entry_script.py` / `env_info.txt` | 当次全部超参数 / 入口脚本副本 / Python、torch、pip freeze、nvidia-smi |
| `folds.json` | 每折训练/验证/测试窗口数,留出被试 |
| `fold_XX_<折名>/history.csv` | 逐轮: lr、train 运行时 loss/acc、train(eval 模式) loss/acc/macro-F1/bacc、val 同上、test 同上、耗时、是否最佳 |
| `fold_XX_<折名>/curve_{loss,acc,macro_f1,bacc}.png`、`curves_overview.png` | 逐轮曲线(标出最佳轮和早停轮、多数类基线) |
| `fold_XX_<折名>/confusion_matrix.png`、`test_predictions.npz` | 混淆矩阵;测试窗口的真实/预测/概率/被试/trial |
| `fold_XX_<折名>/best.pt`、`last.pt` | 验证精度最佳轮的权重 / 停止时的权重 |
| `fold_XX_<折名>/result.json` | 是否早停、停止原因、最佳轮、停止轮、最佳权重上的 train/val/test 指标、拟合诊断 |
| `summary.csv` `summary.json` `report.md` `summary_*.png` | 全部折的汇总、早停统计、欠拟合嫌疑折、汇总图 |
| `status.json` `run.log` `admission_log.csv` `logs/` | 实时进度 / 调度日志 / 每次加进程时的显存内存 / 每折 stdout |

判断欠拟合:对照 `curves_overview.png` 里 *train (eval mode)* 与 *val* 曲线。训练精度本身很低 = 欠拟合;训练高、验证低 = 过拟合 / 跨被试差异;
停止时 val 还在涨且没触发早停 = `max_epochs` 不够(`report.md` 会列出)。

**早停规则**: 只看验证集精度(`monitor="val_acc"`,不看 loss);连续 `patience=10` 轮没有比历史最佳高出 `min_delta=0.005` 就停,且至少训练 `min_epochs` 轮(留一被试 50、逐被试 7:3 为 150,因为逐被试训练集很小、每轮步数少);
`max_epochs`(留一被试 400、7:3 为 600)。测试集曲线每轮也会记录,但**只作诊断,不参与早停/选模型**。最终测试用验证精度最佳轮的权重。
学习率默认恒定(`sched="none"`):冒烟实验里 `plateau` 调度会在训练精度还没收敛时就把学习率降光,造成人为欠拟合。

## 6. 多进程调度与资源阈值

`runner.py` 把每一折作为独立子进程放到 GPU 上:单卡显存(含别人占用)≤ 85%、服务器内存 ≤ 80%;**一个个加**:拿全局锁 → 检查 → 启动 1 个 → 等 5 秒 → 再检查下一个;
新进程在 40 秒预热期内按"预估占用"提前预留(预估值会按实测自动上调);每卡最多 4 个进程。多个入口脚本同时运行时通过 `/mnt/czy-data2/.eegbase_admission.lock` 互相排队。
折失败(如显存被别人占满)自动重试 2 次;断点续跑: `resume_run_dir="runs/<已有目录>"`。

## 7. 后续怎么在这个框架上改

- **新损失 / 对比学习**: 在 `eegbase/losses.py` 写 `criterion(out, y, batch)`(`batch` 里有 `x, y, idx(全局窗口下标), subject, trial`),注册到 `LOSSES`;模型可以返回
  `{"logits":..., "feat":...}` 字典。入口脚本里把 `loss=dict(name="你的损失", ...)` 改掉即可。
- **新主干**: 在 `eegbase/models/` 写 `nn.Module`(输入 `[B, C, T]`),在 `models/__init__.py` 的 `MODELS` 注册。需要 max-norm 之类约束就实现 `apply_constraints()`。
- **新划分协议**(如 KFCS、按曲目分组): 在 `eegbase/data/splits.py` 写函数返回 `Fold` 列表,加进 `PROTOCOLS`。
- **音频分支**: 缓存里 `set_id/inst_id/group` 能对应到 `Stimuli/Megaset A|B/SetXX-<乐器>.wav`(材料包 zenodo 16038976 v1.0.0)。
- 两个项目的 `eegbase/` 是同一份代码的拷贝,改一处后要同步另一处(本地源在 `E:\!ClaudeDesktopWorkplace\eeg_baselines\eegbase`,用 `deploy/deploy.sh` 同步)。

## 8. 模型说明

- **EEGNet**(Lawhern 2018,`models/eegnet.py`): F1=8, D=2, F2=16, dropout 0.5, 时间卷积核长 = 0.5 s × 采样率(100 点)、可分离核 25;max-norm 约束。
- **DAEST**(`models/daest.py`): 官方 `Conv_att_simple_new` 主干原样(时间卷积 → 4 路膨胀多尺度空间卷积 → 动态注意力 DyA),只去掉对比学习用的投影头;
  特征沿时间平均 → BatchNorm1d(对应官方对特征做的训练集标准化)→ MLP[128,64](dropout 0.1)→ 分类。**端到端监督训练,不做对比学习预训练**。
  官方参数是 125 Hz 的,按 200 Hz 缩放: `timeFilterLen 30→48`,`dilation (1,3,6,12)→(1,5,10,19)`(第一项必须为 1),`seg_att 15→24`。
  DAEST 官方优化器 lr=7e-4, wd=1.5e-4 也沿用。
