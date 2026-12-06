"""单折工作进程入口: python -m eegbase.fold_worker <run_dir> <fold_id>
(由 runner 启动,参数只是"跑哪一折",所有超参数都来自 run_dir/config.json)。"""
import sys
import traceback
from pathlib import Path

from .trainer import train_fold
from .utils import load_json


def main():
    run_dir, fold_id = Path(sys.argv[1]), int(sys.argv[2])
    cfg = load_json(run_dir / "config.json")
    try:
        train_fold(cfg, fold_id, run_dir)
    except Exception:
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
