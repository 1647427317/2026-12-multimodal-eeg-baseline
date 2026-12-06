# 2026-12 多模态 EEG 基线实验

两个 EEG 数据集上的基线实验：**DAAMEE**（情绪效价二分类，31 人）和 **EAV**（5 类情绪，43 人）。两个主干（EEGNet、DAEST）× 两种划分协议（留一被试、逐被试 7:3）。

EEG 波形直接进网络，不提手工特征（不做 DE 等频域特征提取）。

## 仓库结构

```
├── DAAMEE_基线/              DAAMEE 数据集，自建预处理流水线
├── DAAMEE_Prosess基线/       DAAMEE 数据集，改用作者官方代码的预处理
├── EAV基线/                  EAV 数据集
└── README.md                 本文件
```

三个目录结构相同，都是一个 `eegbase/` 框架 + 若干 `train_*.py` 入口脚本 + `runs/` 结果目录。

### 为什么 DAAMEE 有两个目录

原论文的预处理细节写得含糊，我先按论文描述实现了一版（`DAAMEE_基线`），后来拿到作者的原始脚本 `mydataConverter_incl8class.py`，发现实际做法有三处不同：

| 环节 | 自建版 | 作者代码实际做法 |
|---|---|---|
| 参考 | 再显式做一次共同平均参考 | **不做**（EDF 本身就是平均参考） |
| 降采样 | `scipy.resample_poly` | MNE `epochs.decimate(5)` |
| 标签阈值 | `>= 5` 为高 | **`> 5`** 为高（等于 5 记为低） |

于是按作者代码重做了一份预处理（`DAAMEE_Prosess基线`），用来验证原实现的偏差有多大。

**实测两版数据在同一个窗口上的波形相关系数 0.9215**，标签只差 84 / 13888 个窗口（0.6%）。两版的实验结果几乎一样，说明预处理细节不是瓶颈。

## 实验设置

| 项目 | 内容 |
|---|---|
| 主干 | EEGNet（紧凑 CNN）、DAEST（多尺度空间卷积 + 动态注意力） |
| 划分 | `loso` 留一被试；`split73` 逐被试按 trial 边界 7:3 |
| 损失 | 交叉熵 |
| 优化器 | Adam（EEGNet lr 1e-3；DAEST lr 7e-4, wd 1.5e-4） |
| 早停 | **只看验证集精度**，patience 10，min_delta 0.005 |
| 测试 | 用验证精度最佳轮的权重评估 |

数据规模：DAAMEE 13888 个窗口 `[32, 203]`（31 人 × 16 trial × 28 窗，200 Hz，1.015 s），EAV 16800 个窗口 `[30, 500]`（42 人 × 100 trial × 4 窗，100 Hz，5 s）。

## 结果

### DAAMEE（效价二分类，多数类基线 0.68）

| 流水线 | 主干 | 协议 | 折数 | Accuracy | Macro-F1 | Balanced Acc |
|---|---|---|---|---|---|---|
| 自建 | EEGNet | LOSO | 31 | 0.5313 ± 0.1641 | 0.4501 | 0.5241 |
| 自建 | DAEST | LOSO | 31 | 0.5544 ± 0.1571 | 0.4983 | 0.5505 |
| 自建 | EEGNet | 7:3 | 31 | 0.6456 ± 0.1802 | 0.5366 | 0.5735 |
| 自建 | DAEST | 7:3 | 31 | 0.6270 ± 0.1982 | 0.5353 | 0.5690 |
| 作者 | EEGNet | LOSO | 31 | 0.5391 ± 0.1917 | 0.4580 | 0.5353 |
| 作者 | DAEST | LOSO | 31 | 0.5441 ± 0.1492 | 0.4916 | 0.5306 |
| 作者 | EEGNet | 7:3 | 31 | 0.6382 ± 0.1828 | 0.5335 | 0.5691 |
| 作者 | DAEST | 7:3 | 31 | 0.6282 ± 0.1978 | 0.5369 | 0.5628 |

### EAV（5 类情绪，随机水平 0.20）

| 主干 | 协议 | 折数 | Accuracy | Macro-F1 |
|---|---|---|---|---|
| EEGNet | LOSO | 42 | 0.3654 ± 0.0812 | 0.3147 |
| DAEST | LOSO | 42 | 0.3930 ± 0.0774 | 0.3425 |
| EEGNet | 7:3 | 42 | 0.4534 ± 0.1421 | 0.4264 |
| DAEST | 7:3 | 42 | 0.4661 ± 0.1132 | 0.4409 |

### 怎么读

1. **先看多数类基线再看 Accuracy。** DAAMEE 的效价标签在被试内很不平衡（有的被试 16 个 trial 全是"高"），Accuracy 会被多数类撑起来。这种情况看 Balanced accuracy 或 Macro-F1 才公平。
2. **`split73` 与 `loso` 不可直接比较。** `split73` 是同一个人自己的数据分训练和测试，`loso` 是跨被试，难度完全不同。
3. **DAAMEE 跨被试基本是随机水平**（Balanced Acc 52–55%），这和原论文自己报的 LOSO 约 51–52% 吻合，不是代码问题。
4. **两套 DAAMEE 流水线结果几乎一样**，印证了上面 0.92 的相关系数。

## 结果文件在哪

每次实验一个目录，`runs/<时间戳>_<实验名>/`：

```
runs/2026-12-04_04-31-39_DAAMEE_EEGNet_LOSO_valence/
├── config.json               本次全部超参数
├── entry_script.py           当时跑的那个训练脚本副本
├── env_info.txt              Python / torch / CUDA 版本
├── admission_log.csv         多进程调度日志（显存、内存、进程数）
├── summary.csv / summary.json    所有折的汇总
├── report.md                 中文报告
├── summary_*.png             汇总图（每折精度、箱线图、平均曲线、合并混淆矩阵）
└── fold_00_loso_sub01/       每一折的详细产物
    ├── history.csv           逐轮 loss / acc / val / test
    ├── curve_loss.png        损失曲线
    ├── curve_acc.png         精度曲线
    ├── curves_overview.png   四条曲线合一张
    ├── confusion_matrix.png
    ├── best.pt               验证精度最佳轮的权重
    ├── last.pt               最后一轮的权重
    ├── test_predictions.npz  测试集预测（可重算任意指标）
    ├── result.json           该折最终指标
    └── train.log             该折完整训练日志
```

想看收敛情况，直接打开 `curves_overview.png`；想看某个具体数字，读 `result.json` 或 `summary.csv`。

## 复现

```bash
# 环境
conda create -n eegbase python=3.10
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple

# 跑一个实验（超参数都写在脚本顶部 CFG 里，不需要命令行参数）
python train_baseline_EEGNet_LOSO.py
```

`cache/` 目录没有上传（约 1.3 GB 预处理数据），需要用各目录下的 `build_cache.py` 从原始数据集重新生成。

## 已知取舍

1. **DAAMEE 的效价标签在被试内极不平衡**，sub-02/22/29/31 的 16 个 trial 全部评为"高"，这些折的测试集只有一类，Accuracy 等于猜多数类。请对照每行的多数类基线看。
2. **`split73` 的验证集是从训练部分划出来的**（作者官方没有验证集，固定轮数训练）。
3. **DAEST 主干是端到端监督训练**，没做官方的对比学习预训练，所以不能直接和论文的 DAEST 数字比。
4. **EAV 只用了 EEG 模态**，音频和视频没做。
