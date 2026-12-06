"""用已保存的 history.csv / result.json 重新画所有折的图和汇总图(不重新训练)。
用法:  python -m eegbase.replot <runs/某次实验目录>"""
import sys
from pathlib import Path

import pandas as pd

from .aggregate import aggregate_run
from .plotting import plot_fold
from .utils import load_json


def replot(run_dir):
    run_dir = Path(run_dir)
    cfg = load_json(run_dir / "config.json")
    for rj in sorted(run_dir.glob("fold_*/result.json")):
        r = load_json(rj)
        h = pd.read_csv(rj.parent / "history.csv")
        plot_fold(h, rj.parent, f"{cfg['exp_name']} | {r['fold_name']}", chance=r["majority_baseline_test"],
                  best_epoch=r["best_epoch"], stop_epoch=r["stop_epoch"] if r["early_stopped"] else None)
    aggregate_run(run_dir)


if __name__ == "__main__":
    replot(sys.argv[1])
