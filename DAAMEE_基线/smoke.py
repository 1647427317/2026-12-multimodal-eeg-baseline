"""冒烟测试: python smoke.py <项目目录> <入口脚本文件名>  -> 在 runs_smoke/ 下只跑前两折、每折 3 轮,全流程(调度/训练/出图/汇总)。"""
import importlib.util
import sys
from pathlib import Path

proj = Path(sys.argv[1]).resolve()
entry = proj / sys.argv[2]
sys.path.insert(0, str(proj))
spec = importlib.util.spec_from_file_location("entry_mod", entry)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
cfg = mod.CFG
cfg["debug"] = dict(enabled=True, folds=[0, 1], max_epochs=3)
cfg["out"] = dict(runs_dir="runs_smoke")
cfg["parallel"]["max_procs_per_gpu"] = 1
from eegbase.runner import run_experiment  # noqa: E402

run_experiment(cfg, entry_script=str(entry))
