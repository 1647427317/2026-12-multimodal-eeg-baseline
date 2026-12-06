"""实验调度器: run_experiment(CFG)

流程: 建 runs/<时间>_<实验名>/ -> 写 config.json / 入口脚本副本 / 环境信息 / folds.json
      -> 把每个 fold 作为独立子进程(eegbase.fold_worker)逐个加到 GPU 上(显存<=85%、内存<=80%,一个个加,
         每加一个等 5 s 再检查) -> 失败自动重试 -> 全部结束后汇总(summary.csv / report.md / 图)。
断点续跑: CFG["resume_run_dir"] = "runs/某次实验目录" 即可,已有 result.json 的折会跳过。
实时进度: 运行目录下的 status.json(每几秒刷新)、run.log、admission_log.csv。
"""
import copy
import csv
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from .utils import Tee, dump_json, now_str


def _fold_dir_name(fold):
    return f"fold_{fold.fold_id:02d}_{fold.name}"


def _apply_debug(cfg):
    dbg = cfg.get("debug") or {}
    if not dbg.get("enabled"):
        return cfg
    cfg = copy.deepcopy(cfg)
    cfg["train"]["max_epochs"] = int(dbg.get("max_epochs", 3))
    cfg["train"]["min_epochs"] = 0
    cfg["exp_name"] = cfg["exp_name"] + "_DEBUG"
    return cfg


def _env_info(run_dir):
    lines = [f"python {sys.version}", f"platform {platform.platform()}", f"cwd {os.getcwd()}"]
    try:
        import torch
        lines += [f"torch {torch.__version__} cuda {torch.version.cuda} available {torch.cuda.is_available()}"]
    except Exception as e:  # noqa
        lines.append(f"torch import failed {e}")
    try:
        lines.append(subprocess.check_output([sys.executable, "-m", "pip", "freeze"], text=True, timeout=120))
    except Exception as e:  # noqa
        lines.append(f"pip freeze failed {e}")
    try:
        lines.append(subprocess.check_output(["nvidia-smi"], text=True, timeout=20))
    except Exception:
        pass
    (run_dir / "env_info.txt").write_text("\n".join(lines), encoding="utf-8")


def _write_dataset_csv(ds, data_cfg, path):
    """每条样本一行:送进网络的原始数据清单。结果异常时先拿它核对数据本身。"""
    import numpy as np
    meta = ds.meta
    valid_set = set(int(i) for i in ds.valid)
    n = ds.X.shape[0]
    cols = ["index", "subject", "trial", "window", "label", "label_name",
            "n_channels", "n_times", "fs", "used", "drop_reason"]
    has_win = "win" in meta
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for i in range(n):
            used = i in valid_set
            has_yc = "y_cont" in meta
            if used:
                reason = ""
            elif has_yc and np.isnan(meta["y_cont"][i, 0]):
                reason = "label_nan"
            elif data_cfg.get("subjects") and meta["subject"][i] not in data_cfg["subjects"]:
                reason = "subject_filtered"
            elif not data_cfg.get("include_practice", True) and meta["trial"][i] == 0:
                reason = "practice_trial"
            else:
                reason = "filtered"
            lab = int(ds.y[i]) if used else -1
            w.writerow([i, int(meta["subject"][i]), int(meta["trial"][i]),
                        int(meta["win"][i]) if has_win else -1,
                        lab, ds.class_names[lab] if used else "",
                        ds.n_chans, ds.n_times, ds.fs, "true" if used else "false", reason])


def _write_split_csv(folds, path):
    """一行一个窗口,一列一折:tr / va / te。用来一眼看出验证集有没有从测试被试里漏出来。"""
    import numpy as np
    n = int(max(max(f.train.max(initial=-1), f.val.max(initial=-1), f.test.max(initial=-1)) for f in folds)) + 1
    cols = np.full((n, len(folds)), "", dtype=object)
    for k, f in enumerate(folds):
        cols[f.train, k] = "tr"
        cols[f.val, k] = "va"
        cols[f.test, k] = "te"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["index"] + [f"{f.fold_id}:{f.name}" for f in folds])
        for i in range(n):
            w.writerow([i] + list(cols[i]))


def run_experiment(cfg, entry_script=None):
    from .aggregate import aggregate_run
    from .data.dataset import load_dataset
    from .data.splits import make_folds
    from .sysmon import Admission, admission_lock

    cfg = _apply_debug(cfg)
    entry = Path(entry_script or sys.argv[0]).resolve()
    project_dir = entry.parent
    resume = cfg.get("resume_run_dir") or os.environ.get("EEGBASE_RESUME")
    if resume:
        run_dir = Path(resume).resolve()
        log = Tee(run_dir / "run.log")
        log(f"RESUME run {run_dir}")
    else:
        run_dir = (project_dir / cfg["out"]["runs_dir"] / f"{now_str()}_{cfg['exp_name']}").resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        log = Tee(run_dir / "run.log")
        dump_json(cfg, run_dir / "config.json")
        shutil.copy(entry, run_dir / "entry_script.py")
        _env_info(run_dir)
    (run_dir / "logs").mkdir(exist_ok=True)

    ds = load_dataset(cfg["data"])
    folds = make_folds(ds, cfg["protocol"], cfg["seed"])
    dump_json([dict(fold_id=f.fold_id, name=f.name, n_train=len(f.train), n_val=len(f.val), n_test=len(f.test),
                    info=f.info) for f in folds], run_dir / "folds.json")
    if not (run_dir / "dataset.csv").exists():
        _write_dataset_csv(ds, cfg["data"], run_dir / "dataset.csv")
    if not (run_dir / "split_assignment.csv").exists():
        _write_split_csv(folds, run_dir / "split_assignment.csv")
    sel = (cfg.get("debug") or {}).get("folds") if (cfg.get("debug") or {}).get("enabled") else None
    todo = [f.fold_id for f in folds if (sel is None or f.fold_id in sel)]
    done = {i for i in todo if (run_dir / _fold_dir_name(folds[i]) / "result.json").exists()}
    pending = [i for i in todo if i not in done]
    log(f"experiment {cfg['exp_name']}: {len(folds)} folds, {len(done)} already done, {len(pending)} to run; run_dir={run_dir}")
    log(f"dataset windows valid={len(ds.valid)}, classes={ds.class_names}")

    par = cfg["parallel"]
    adm = Admission(par, run_dir=str(run_dir))
    gpu_ids = list(par.get("gpu_ids", []))
    max_retries = int(par.get("max_retries", 2))
    running, attempts, failed = {}, {}, []
    t_begin = time.time()
    adm_csv = run_dir / "admission_log.csv"
    if not adm_csv.exists():
        with open(adm_csv, "w", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(["time", "fold_id", "gpu", "decision", "status"])
    last_status = 0.0

    def write_status():
        dump_json(dict(
            time=now_str(), elapsed_min=(time.time() - t_begin) / 60, total_folds=len(todo),
            done=sorted(i for i in todo if (run_dir / _fold_dir_name(folds[i]) / "result.json").exists()),
            running={str(i): dict(gpu=v["gpu"], since_min=(time.time() - v["t0"]) / 60) for i, v in running.items()},
            pending=pending, failed=failed, resources=adm.status_line()), run_dir / "status.json")

    while pending or running:
        # 1) 回收已结束的子进程
        for i in list(running):
            p = running[i]["proc"]
            if p is None:                      # 外部(孤儿)worker: 没有 Popen,靠 result.json 或进程消失来判断
                done_ok = (run_dir / _fold_dir_name(folds[i]) / "result.json").exists()
                alive = any(w.get("run_dir") == str(run_dir) and str(w.get("fold")) == str(i)
                            for w in adm.list_workers_ext())
                if done_ok:
                    log(f"fold {i} ({folds[i].name}) finished OK (orphaned worker)")
                    del running[i]
                elif not alive:
                    attempts[i] = attempts.get(i, 0) + 1
                    log(f"fold {i} ({folds[i].name}) orphaned worker disappeared without result (attempt {attempts[i]})")
                    if attempts[i] <= max_retries:
                        pending.insert(0, i)
                    else:
                        failed.append(i)
                    del running[i]
                continue
            if p.poll() is not None:
                running[i]["logf"].close()
                ok = (run_dir / _fold_dir_name(folds[i]) / "result.json").exists()
                if ok:
                    log(f"fold {i} ({folds[i].name}) finished OK on gpu{running[i]['gpu']}")
                else:
                    attempts[i] = attempts.get(i, 0) + 1
                    tail = Path(running[i]["log"]).read_text(encoding="utf-8", errors="ignore").splitlines()[-6:]
                    log(f"fold {i} ({folds[i].name}) FAILED (exit {p.returncode}, attempt {attempts[i]}): " + " | ".join(tail))
                    if attempts[i] <= max_retries:
                        pending.insert(0, i)
                        time.sleep(15)
                    else:
                        failed.append(i)
                del running[i]
        # 2) 逐个加进程
        if pending:
            with admission_lock(adm.lock_path):
                gpu, why = adm.decide()
                if gpu is not None:
                    i = pending[0]
                    if any(w.get("run_dir") == str(run_dir) and str(w.get("fold")) == str(i) for w in adm.list_workers_ext()):
                        pending.pop(0)
                        running[i] = dict(proc=None, gpu=-1, t0=time.time(), logf=None, log="", external=True)
                        log(f"fold {i} is already running in an orphaned worker -> attach and wait")
                        continue
                    pending.pop(0)
                    logp = run_dir / "logs" / f"worker_fold{i:02d}.log"
                    logf = open(logp, "a", encoding="utf-8")
                    env = os.environ.copy()
                    env.update(CUDA_VISIBLE_DEVICES=("" if gpu < 0 else str(gpu)), OMP_NUM_THREADS=str(par.get("cpu_threads", 2)),
                               MKL_NUM_THREADS=str(par.get("cpu_threads", 2)), OPENBLAS_NUM_THREADS=str(par.get("cpu_threads", 2)),
                               PYTHONPATH=str(project_dir), PYTHONUNBUFFERED="1")
                    proc = subprocess.Popen([sys.executable, "-u", "-m", "eegbase.fold_worker", str(run_dir), str(i)],
                                            cwd=str(project_dir), env=env, stdout=logf, stderr=subprocess.STDOUT)
                    running[i] = dict(proc=proc, gpu=gpu, t0=time.time(), logf=logf, log=str(logp))
                    time.sleep(adm.settle)                 # 让新进程的显存/内存升上来,再放行下一个
                    with open(adm_csv, "a", newline="", encoding="utf-8") as f:
                        csv.writer(f).writerow([now_str(), i, gpu, why, adm.status_line()])
                    log(f"launched fold {i} ({folds[i].name}) on gpu{gpu} | {why} | after settle: {adm.status_line()}")
                else:
                    time.sleep(0.2)
            if gpu is None:
                time.sleep(float(par.get("poll_seconds", 5)))
        else:
            time.sleep(float(par.get("poll_seconds", 5)))
        if time.time() - last_status > 10:
            write_status()
            last_status = time.time()

    write_status()
    log(f"all folds processed in {(time.time() - t_begin) / 60:.1f} min; failed={failed}")
    summ = aggregate_run(run_dir, log=log)
    if summ:
        log(f"RESULT {cfg['exp_name']}: acc {summ['acc_mean']:.4f} ± {summ['acc_std']:.4f} | macroF1 {summ['macro_f1_mean']:.4f} | "
            f"early-stopped {summ['early_stopped_folds']}/{summ['n_folds_done']} | report: {run_dir / 'report.md'}")
    return run_dir
