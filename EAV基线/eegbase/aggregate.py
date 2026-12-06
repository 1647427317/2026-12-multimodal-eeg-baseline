"""汇总一次实验(runs/<时间>_<实验名>/)里所有折的结果: summary.csv / summary.json / report.md / 汇总图。
可以单独运行:  python -m eegbase.aggregate runs/2026-12-04_xx-xx-xx_实验名
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .plotting import plot_summary
from .utils import dump_json, load_json


def aggregate_run(run_dir, log=print):
    run_dir = Path(run_dir)
    cfg = load_json(run_dir / "config.json")
    rows, hists, cms = [], [], []
    class_names = None
    for rj in sorted(run_dir.glob("fold_*/result.json")):
        r = load_json(rj)
        t, v, tr = r["test"], r.get("val"), r["train_eval"]
        d = r["diagnosis"]
        rows.append(dict(
            fold_id=r["fold_id"], fold_name=r["fold_name"], n_train=r["n_train"], n_val=r["n_val"], n_test=r["n_test"],
            best_epoch=r["best_epoch"], stop_epoch=r["stop_epoch"], epochs_run=r["epochs_run"],
            early_stopped=r["early_stopped"], stop_reason=r["stop_reason"],
            test_acc=t["acc"], test_macro_f1=t["macro_f1"], test_weighted_f1=t["weighted_f1"],
            test_balanced_acc=t["balanced_acc"], majority_baseline=t["majority_baseline"],
            test_acc_last_epoch=r["test_acc_last_epoch"],
            val_acc=v["acc"] if v else np.nan, val_macro_f1=v["macro_f1"] if v else np.nan,
            train_acc_at_best=tr["acc"], train_macro_f1_at_best=tr["macro_f1"],
            train_bacc_at_best=tr.get("balanced_acc", np.nan),
            train_skill=d["train_skill_vs_majority"], train_val_gap=d["train_val_gap"],
            underfit_suspect=d["underfit_suspect"], still_improving_at_stop=d["still_improving_at_stop"],
            underfit_bacc=bool(tr.get("balanced_acc", 1.0) < 0.5 + float(cfg["train"].get("underfit_bacc_margin", 0.15))),
            wall_seconds=r["wall_seconds"], peak_gpu_mem_mb=r["peak_gpu_mem_mb"], n_params=r["n_params"]))
        cms.append(np.array(t["confusion"]))
        hp = rj.parent / "history.csv"
        if hp.exists():
            hists.append(pd.read_csv(hp))
    if not rows:
        log("no finished folds to aggregate")
        return None
    df = pd.DataFrame(rows).sort_values("fold_id").reset_index(drop=True)
    df.to_csv(run_dir / "summary.csv", index=False, encoding="utf-8")
    pooled = np.sum(cms, axis=0)
    pooled_acc = float(np.trace(pooled) / pooled.sum())
    ds_info = load_json(Path(cfg["data"]["cache_dir"]) / "info.json")
    n_cls = pooled.shape[0]
    class_names = ds_info["class_names"] if ds_info.get("dataset") == "eav" else \
        [f"low_{cfg['data'].get('label', 'x')}", f"high_{cfg['data'].get('label', 'x')}"][:n_cls]
    summ = dict(
        exp_name=cfg["exp_name"], protocol=cfg["protocol"], model=cfg["model"]["name"], n_folds_done=len(df),
        acc_mean=df["test_acc"].mean(), acc_std=df["test_acc"].std(), macro_f1_mean=df["test_macro_f1"].mean(),
        macro_f1_std=df["test_macro_f1"].std(), balanced_acc_mean=df["test_balanced_acc"].mean(),
        balanced_acc_std=df["test_balanced_acc"].std(), majority_baseline_mean=df["majority_baseline"].mean(),
        pooled_acc=pooled_acc, pooled_confusion=pooled, early_stopped_folds=int(df["early_stopped"].sum()),
        hit_max_epochs_folds=int((df["stop_reason"] == "max_epochs").sum()),
        underfit_suspect_folds=int(df["underfit_suspect"].sum()), underfit_bacc_folds=int(df["underfit_bacc"].sum()),
        still_improving_folds=int(df["still_improving_at_stop"].sum()),
        mean_best_epoch=df["best_epoch"].mean(), total_wall_hours=df["wall_seconds"].sum() / 3600)
    dump_json(summ, run_dir / "summary.json")
    plot_summary(df, hists, run_dir, f"{cfg['exp_name']}", class_names, pooled)

    L = [f"# {cfg['exp_name']}", "",
         f"- 协议: `{cfg['protocol']}`  模型: `{cfg['model']['name']}`  已完成折数: {len(df)}",
         f"- 配置: `config.json`(全部超参数),入口脚本副本: `entry_script.py`", "",
         "## 结果(测试集,取验证精度最佳轮的权重)", "",
         f"| 指标 | 均值 ± 标准差(跨折) |", "|---|---|",
         f"| Accuracy | {summ['acc_mean']:.4f} ± {summ['acc_std']:.4f} |",
         f"| Macro-F1 | {summ['macro_f1_mean']:.4f} ± {summ['macro_f1_std']:.4f} |",
         f"| Balanced accuracy | {summ['balanced_acc_mean']:.4f} ± {summ['balanced_acc_std']:.4f} |",
         f"| 多数类基线(猜最多的类) | {summ['majority_baseline_mean']:.4f} |",
         f"| 合并所有折预测的 Accuracy | {summ['pooled_acc']:.4f} |", "",
         "## 早停 / 拟合诊断", "",
         f"- 早停触发的折: {summ['early_stopped_folds']} / {len(df)};跑满 max_epochs 仍未触发早停的折: {summ['hit_max_epochs_folds']}"
         f"(这些折可能训练不足,请把 max_epochs 调大)",
         f"- 平均最佳轮次: {summ['mean_best_epoch']:.1f};单折总耗时累计 {summ['total_wall_hours']:.2f} 小时",
         f"- 欠拟合嫌疑折①(按训练集 accuracy 相对多数类基线的提升 < {cfg['train'].get('underfit_skill_threshold', 0.4)} 判定,"
         f"类别不平衡时偏敏感): {summ['underfit_suspect_folds']}",
         f"- 欠拟合嫌疑折②(按训练集 balanced accuracy < 0.5 + {cfg['train'].get('underfit_bacc_margin', 0.15)} 判定,更稳健): "
         f"{int(df['underfit_bacc'].sum())}",
         f"- 停止时验证精度仍在上升的折(且不是被早停停掉的): {summ['still_improving_folds']}", "",
         "判读方法: 看每折 `curves_overview.png`——train(eval) 精度很低且和 val 一起低 = 欠拟合(加容量 / 加轮数 / 调学习率);",
         "train 很高而 val 低 = 过拟合/跨被试差异;val 曲线到最后还在上升且没早停 = 轮数不够。",
         "val loss 上升但 val acc 平稳 = 跨被试常见现象,不一定需要停。", "",
         "## 数据核对(结果异常时先看这里)", "",
         "- `dataset.csv`:每条样本一行(被试 / trial / 窗口 / 标签 / 是否使用 / 被丢弃的理由)",
         "- `split_assignment.csv`:一行一个窗口、一列一折,值 `tr` / `va` / `te`;用来确认验证集没有从测试被试里漏出来",
         "## 逐折结果", "", df[["fold_name", "n_train", "n_val", "n_test", "best_epoch", "stop_epoch", "stop_reason",
                                "test_acc", "test_macro_f1", "majority_baseline", "train_acc_at_best", "val_acc",
                                "underfit_suspect"]].round(4).to_markdown(index=False) if _has_tabulate() else
         df[["fold_name", "best_epoch", "stop_reason", "test_acc", "test_macro_f1", "train_acc_at_best", "val_acc"]].round(4).to_string(index=False)]
    (run_dir / "report.md").write_text("\n".join(L), encoding="utf-8")
    log(f"aggregated {len(df)} folds: acc {summ['acc_mean']:.4f} ± {summ['acc_std']:.4f}, "
        f"F1 {summ['macro_f1_mean']:.4f}, early-stopped {summ['early_stopped_folds']}/{len(df)}")
    return summ


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    aggregate_run(sys.argv[1])
