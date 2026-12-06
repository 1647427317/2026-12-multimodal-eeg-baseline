# DAAMEE_Prosess 基线(按作者代码重新预处理后的 DAAMEE)

服务器路径: `/mnt/czy-data2/DAAMEE_Prosess基线/`
预处理后的数据集: `/mnt/czy-data2/dataset/DAAMEE_Prosess/`(只读使用;原始数据 `/mnt/czy-data2/dataset/DAAMEE/` 只读)
Python 环境: `/mnt/czy-data2/conda_envs/eegbase`

## 1. 这个项目和 `DAAMEE_基线` 的区别

`DAAMEE_基线` 用的是我按论文描述自己搭的流水线(显式做了一次共同平均参考 CAR)。本项目改用**作者自己发布的转换脚本**
`mydataConverter_incl8class.py`(Zenodo 16921765,源码存于 `E:\!ClaudeDesktopWorkplace\eeg_baselines\reference\`)的实际做法,
逐条对齐,差异如下:

| 环节 | `DAAMEE_基线`(我之前写的) | 本项目(作者代码) |
|---|---|---|
| 参考 | 显式 `set_eeg_reference('average')` 再算一次 | **不做**。EDF 里已是平均参考(`*_eeg.json: EEGReference=Average`),作者直接滤波 |
| 滤波 | 1–45 Hz FIR 零相位 | 同: `raw.filter(l_freq=1, h_freq=45)`(MNE 默认 firwin 零相位) |
| 没做的步骤 | — | 陷波 / 坏道插值 / ASR / ICA 在作者脚本里都是**默认关闭**,本项目同样关闭 |
| epoch | events 的 trial_start +0.79 s,长 28.42 s,线性去趋势 | 同:`Epochs(tmin=0.79, tmax=29.21, detrend=1)` |
| 标准化 | 每 epoch 每通道 z-score | 同:`apply_function(zscore, axis=-1)` |
| 降采样 | `scipy.resample_poly` 1000→200 | 同:MNE `epochs.decimate(5)`(默认 resample_poly 多相重采样) |
| 标签 | `rating >= 5` 为高 | **`rating > 5` 为高**(作者的 `absolute` 规则;等于 5 记为低) |
| 切窗 | 28 × 1.015 s(203 点) | 同:作者分析脚本 `mne.make_fixed_length_epochs(duration=1.015)` |

两条流水线得到的形状相同:`[13888, 32, 203]`,31 人 × 16 trial × 28 窗。

**实测差异**(`compare_pipelines.py`,抽样 4000 窗,按 (被试, trial, 窗口) 逐行对齐):

- 同一窗口的波形平均相关系数 **0.9215**,均方根差 0.280(波形幅度 std 约 1.0)。
  差异主要来自"多做了一次平均参考"和"resample_poly 参数不同",不是数据错位。
- 标签:`>=5` 与 `>5` 两种规则只差 **84 / 13888 个窗口**(0.6%),基本不影响结论。

所以两次实验可以互相印证,但不是重复劳动。

### 补充核对(作者代码 Zenodo 16921765 v1.1.0 原文,逐条确认)

- **滤波参数**:作者只写 `filter(l_freq=1, h_freq=45)`,其余走 MNE 默认——`method='fir'`、`phase='zero'`、
  `fir_window='hamming'`、`fir_design='firwin'`、`filter_length='auto'`(1000 Hz 下 3301 点 = 3.301 s)。本脚本同样只传这两个参数,所以一致。
- **点数**:`Epochs(tmin=0.79, tmax=29.21)` 两端都包含,实际是 **28421 点**(不是 28420);`decimate(5)` 后 **5685 点**。
  28 × 203 = 5684,多出来的最后 1 点不属于任何整窗,丢弃。
- **标签对齐**:作者用 `dropna(subset=['valenceResp.response'])` 后按行号与 epoch 对应,若有被试练习曲没打分就会整体错位。
  本脚本对 31 人逐一断言"评分行数 == epoch 数"且"事件码顺序 == events.tsv 顺序",**31 人全部通过**(都是 16 行)。
- **作者脚本的一个 bug**:按高/低拼接保存的那段用了未定义的变量 `labels`,又被裸 `try/except: continue` 吞掉,
  所以作者的 `sub-XX_label-HV.fif` 这类文件很可能根本没生成出来(八分类那段用的是 `epoch_labels`,正常)。本脚本不依赖它。
- **⚠ 与论文实现的一处有意差异**:作者是把同一类的 epoch **首尾相接**后再 `make_fixed_length_epochs(1.015)` 切窗,
  这会在拼接处产生**跨两个 trial 的混合窗口**(3 个 trial 出 2 个、8 个出 7 个),而且 TorchEEG 里 `trial_id = index // 28`
  在靠后的 trial 上会错位,`KFoldGroupbyTrial` 的分组因此并不精确。本脚本按 trial 分别切窗,**不产生混合窗口**;
  所以同样的数据在这里的窗口数是严格的 16 × 28 = 448/人,做"同 trial 不跨集合"的划分才是可靠的。

## 2. 预处理脚本

`DAAMEE数据预处理脚本.py`,无命令行参数即可运行(可选 `--dry-run`、`--subjects 01,02`):

```bash
cd /mnt/czy-data2/DAAMEE_Prosess基线
/mnt/czy-data2/conda_envs/eegbase/bin/python -I DAAMEE数据预处理脚本.py
```

产出的目录结构:

```text
/mnt/czy-data2/dataset/DAAMEE_Prosess/
  processed/sub-XX/
    valence/sub-XX_label-HV.npz   ← 作者按类别拼接的数组(32 × (n_trial×5685)),外加 times/ch_names/试次号/评分/曲目
    valence/sub-XX_label-LV.npz
    arousal/… , dominance/…
    VAD/sub-XX_label-HVHALD.npz   ← 作者代码里的八分类(V*4+A*2+D)拼接文件
    epochs_by_trial.npz           ← 额外:按 trial 分开存(不拼接),下游切窗不用再推边界
    meta.json                     ← 该被试的试次数、通道、时长、各类计数、多数类基线
  cache/X.npy  meta.npz  info.json  trials.csv   ← 训练框架直接读的整块窗口缓存
  manifest.json
```

作者是按 (被试, 类别) 把同类 epoch 沿时间轴**首尾相接**存成一个文件的,不保留 trial 边界;我在**不改动那部分数值**的前提下,
额外按 trial 存了一份(`epochs_by_trial.npz` / `cache/meta.npz` 里的 `trial` 列),否则没法做"同一 trial 的窗口不能跨集合"的划分。
文件格式从 `.fif` 换成 `.npz`(只是容器不同,数组一样)。

## 3. 训练:和 `DAAMEE_基线` 完全同一个框架

```bash
cd /mnt/czy-data2/DAAMEE_Prosess基线
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_EEGNet_LOSO.py      # EEGNet + 留一被试
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_EEGNet_split73.py   # EEGNet + EAV 式 7:3
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_DAEST_LOSO.py       # DAEST 主干 + 留一被试
/mnt/czy-data2/conda_envs/eegbase/bin/python train_baseline_DAEST_split73.py    # DAEST 主干 + 7:3
```

框架、早停规则、输出文件、调度规则、后续扩展方法全部同 `DAAMEE_基线/README.md` 第 1、2、5、6、7 节(那是同一份 `eegbase/` 代码)。
两个项目唯一的差别在 `CFG["data"]["cache_dir"]` 和标签规则 `label_rule="gt"`。

## 4. 这次的适配检查(确认不需要改网络结构)

- 窗口长度:两条流水线都是 **203 点 @200 Hz**(1.015 s),所以 EEGNet 的时间卷积核(0.5 s = 100 点)、DAEST 的
  `timeFilterLen=48 / dilation=(1,5,10,19) / seg_att=24` 都原样适用,**入口卷积不需要改**。
- 通道数:32,与之前一致(含 M1/M2/Fpz;作者头皮数据 `removeFpz=False` 不删 Fpz)。
- 加载:缓存的字段结构相同(只有 `y_cont` 由处理脚本直接给出,不再由 beh 现算),唯一要改的是标签阈值方向,
  已在 `eegbase/data/dataset.py` 增加 `label_rule` 并默认 `"gt"`。
- 每 trial 28 窗、共 13888 窗;`epochs_by_trial.npz` 里 5685 点 = 28×203+1,最后一个点不属于任何整窗,丢掉(与作者 `make_fixed_length_epochs` 的行为一致)。

## 5. 结果解读注意

DAAMEE 的 valence 二值标签在被试内很不平衡(sub-02、sub-22、sub-29、sub-31 的 16 个 trial 全部评为"高"),这些折的测试集只有一类,
准确率等于"猜多数类"。`report.md` 和 `summary.csv` 里每折都给了 `majority_baseline`,请对照看,不要只报平均值。
