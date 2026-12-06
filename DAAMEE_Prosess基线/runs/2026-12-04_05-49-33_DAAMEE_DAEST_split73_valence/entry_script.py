"""DAAMEE 基线: DAEST 主干(波形直接输入) + split73 协议

直接运行(无需任何命令行参数):   python train_baseline_DAEST_split73.py
所有超参数都写在下面的 CFG 里。运行一次会在 runs/ 下新建 <日期时间>_DAAMEE_DAEST_split73_valence/ 目录,里面有:
  config.json / entry_script.py(本脚本副本) / env_info.txt          复现信息
  folds.json                                                        每折的训练/验证/测试窗口数与被试
  fold_XX_<折名>/  history.csv(逐轮 loss/acc/F1/lr) curve_loss.png curve_acc.png curve_macro_f1.png
                   curve_bacc.png curves_overview.png confusion_matrix.png best.pt last.pt
                   test_predictions.npz result.json(是否早停、最佳轮次、拟合诊断) train.log
  summary.csv / summary.json / report.md / summary_*.png            全部折的汇总
  status.json(实时进度) run.log admission_log.csv logs/worker_foldXX.log
中断后续跑: 把下面 resume_run_dir 改成已有的 runs/... 目录再运行,已完成的折会自动跳过。
"""
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_DIR))

CFG = dict(
    exp_name="DAAMEE_DAEST_split73_valence",
    seed=42,                                   # 随机种子;第 k 折用 seed+k

    # ---------------- 数据 ----------------
    data=dict(
        cache_dir="/mnt/czy-data2/dataset/DAAMEE_Prosess/cache",     # 作者 mydataConverter 流程生成的缓存(只读)
        label="valence",                       # "valence" | "arousal" | "dominance"(缓存里三个连续值都有)
        label_threshold=5.0,                   # 阈值
        label_rule="gt",                       # 与作者 mydataConverter 一致: rating > 5 为高(等于 5 记为低)
        include_practice=True,                 # 每人 16 个 trial,含第 1 个练习曲(论文也用)
    ),

    # ---------------- 划分协议 ----------------
    protocol=dict(
        name="split73",                        # EAV 官方式: 每个被试单独训练,每类按录制顺序前 70% 的 trial 训练、后 30% 测试
        train_ratio=0.7,
        val_ratio_of_train=0.2,                # 从训练部分的"尾部"划出 20% 的 trial 做验证集(早停用);测试集与官方完全相同
    ),

    # ---------------- 模型(波形直接输入,不提 DE 特征) ----------------
    model=dict(
        name="daest",                          # DAEST 官方主干 Conv_att_simple_new + MLP[128,64] 分类头(端到端监督训练)
        n_timeFilters=16,                      # 时间滤波器数(官方 16)
        timeFilterLen=48,                    # 官方 125 Hz 下是 30;按采样率 200/125 缩放
        n_msFilters=4,                         # 每个时间滤波器的空间滤波器数(官方 4)
        msFilter_timeLen=3,                    # 多尺度空间卷积的核长(官方 3)
        dilation_array=(1, 5, 10, 19),                  # 官方 125 Hz 下 (1,3,6,12);第一个必须是 1,其余按采样率缩放
        seg_att=24,                         # 动态注意力的时间窗,官方 125 Hz 下 15,按采样率缩放
        activ="softmax", temp=1.0, has_att=True,
        head_hidden=(128, 64), head_dropout=0.1,    # 注意:括号是元组(Tuple),创建后不可修改
    ),

    # ---------------- 损失 ----------------
    loss=dict(
        name="ce",                             # 交叉熵;以后改进损失在 eegbase/losses.py 里注册后改这里
        label_smoothing=0.0,
        class_weight=None,                     # None 或 "balanced"(按训练集类别频率反比加权)
    ),

    # ---------------- 优化器 / 学习率调度 ----------------
    optim=dict(name="adam", lr=7e-4, weight_decay=1.5e-4),  # 取自 DAEST 官方 config.yaml(lr 0.0007, wd 0.00015)
    sched=dict(
        name="none",                           # 恒定学习率(默认)。"plateau"(验证精度不涨就降学习率)/"cosine" 也可选;
                                               # 实测 plateau 会在训练精度还没收敛时就把学习率降光,造成欠拟合,所以默认关闭
        factor=0.5,                            # plateau: 降学习率的倍数
        patience=4,                            # plateau: 几轮不涨就降
        min_lr=1e-6,
    ),

    # ---------------- 训练循环与早停 ----------------
    train=dict(
        batch_size=32,
        max_epochs=600,                        # 故意设得很大(宁多勿少),靠早停停下
        min_epochs=150,                         # 至少训练这么多轮才允许早停(逐被试训练集只有几百个窗口,每轮仅 4-7 步,轮数要多)
        early_stop=dict(
            monitor="val_acc",                 # 按验证集精度早停(不看 loss);可选 val_macro_f1 / val_bacc
            patience=10,                       # 连续 10 轮没有"明显提升"就停
            min_delta=0.005,                   # "明显提升" = 比历史最佳高出 0.5 个百分点以上
        ),
        eval_train_pass=True,                  # 每轮用 eval 模式完整评估训练集(判断欠拟合用)
        log_test_curve=True,                   # 每轮也记录测试集曲线(仅供诊断,不参与早停/选模型)
        grad_clip=None,
        underfit_skill_threshold=0.4,          # 训练精度相对"多数类基线"的提升低于该比例 -> 报告里标欠拟合嫌疑
    ),

    # ---------------- 多进程调度(显存/内存阈值,一个个加进程) ----------------
    parallel=dict(
        gpu_ids=[0, 1],                        # 可用的 GPU 编号
        max_procs_per_gpu=4,                   # 每张卡最多同时跑的进程数
        gpu_mem_limit=0.85,                    # 单卡显存(含别人的)占用上限
        ram_limit=0.80,                        # 服务器内存占用上限
        settle_seconds=5,                      # 每加一个进程后等几秒再检查
        warmup_seconds=40,                     # 新进程启动后多久内按"预估占用"预留
        est_gpu_mem_gb=1.8,              # 单进程显存预估(运行后自动按实测值上调)
        est_ram_gb=3.5,                        # 单进程内存预估(同上)
        cpu_threads=2,                         # 每个进程的 CPU 线程数
        max_retries=2,                         # 一折失败(如显存被别人占满)最多重试几次
        poll_seconds=5,
        lock_path="/mnt/czy-data2/.eegbase_admission.lock",   # 多个脚本同时跑时共用的"加进程"锁
    ),

    out=dict(runs_dir="runs"),
    resume_run_dir=None,                       # 续跑: 填 "runs/<已有目录>"
    debug=dict(enabled=False, folds=[0, 1], max_epochs=3),    # 冒烟测试: enabled=True 只跑前两折、每折 3 轮
)

if __name__ == "__main__":
    from eegbase.runner import run_experiment
    run_experiment(CFG, entry_script=__file__)
