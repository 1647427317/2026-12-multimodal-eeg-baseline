"""服务器资源监控与"逐个加进程"的准入控制(显存 / 内存阈值)。

规则(来自使用者的要求):
  * 单卡显存占用(含别人的进程)不得超过 gpu_mem_limit(默认 85%);
  * 服务器内存占用不得超过 ram_limit(默认 80%);
  * 进程一个个加: 拿到全局锁 -> 检查 -> 启动 1 个 -> 等 settle_seconds(默认 5 s)让它的显存/内存升上来 -> 释放锁,
    下一个进程(不论来自哪个训练脚本)再重新检查;
  * 刚启动还没来得及占显存的进程,按"预估占用"提前预留,避免连续加爆。
"""
import contextlib
import os
import subprocess
import time

import psutil

WORKER_TAG = "eegbase.fold_worker"


def gpu_info():
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,uuid,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True, timeout=20)
    gpus = {}
    for line in out.strip().splitlines():
        i, uuid, used, total, util = [x.strip() for x in line.split(",")]
        gpus[int(i)] = dict(index=int(i), uuid=uuid, used_mb=float(used), total_mb=float(total), util=float(util))
    return gpus


def gpu_proc_mem(gpus):
    """{pid: used_mb}(只含 nvidia-smi 能看到的计算进程)。"""
    try:
        out = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                       "--format=csv,noheader,nounits"], text=True, timeout=20)
    except Exception:
        return {}
    res = {}
    for line in out.strip().splitlines():
        if "," in line:
            pid, mb = [x.strip() for x in line.split(",")[:2]]
            try:
                res[int(pid)] = float(mb)
            except ValueError:
                pass
    return res


def list_workers():
    """所有正在运行的 fold_worker: [{pid, age, gpu, rss}]。gpu 取自其 CUDA_VISIBLE_DEVICES。"""
    ws = []
    now = time.time()
    for p in psutil.process_iter(["pid", "cmdline", "create_time"]):
        try:
            cmd = " ".join(p.info["cmdline"] or [])
            if WORKER_TAG not in cmd:
                continue
            env = p.environ()
            g = env.get("CUDA_VISIBLE_DEVICES", "")
            parts = [c for c in (p.info["cmdline"] or []) if c]
            run_dir = parts[-2] if len(parts) >= 2 and "/runs" in parts[-2] else ""
            ws.append(dict(pid=p.pid, age=now - p.info["create_time"], run_dir=run_dir,
                           fold=parts[-1] if parts else "",
                           gpu=int(g) if g.strip().isdigit() else -1, rss=p.memory_info().rss))
        except (psutil.NoSuchProcess, psutil.AccessDenied, ProcessLookupError):
            continue
    return ws


@contextlib.contextmanager
def admission_lock(path, poll=0.5):
    import fcntl  # 仅 Linux(服务器)可用
    os.makedirs(os.path.dirname(path), exist_ok=True)
    f = open(path, "a+")
    while True:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except BlockingIOError:
            time.sleep(poll)
    try:
        yield
    finally:
        fcntl.flock(f, fcntl.LOCK_UN)
        f.close()


class Admission:
    def __init__(self, par: dict, run_dir: str = ""):
        self.run_dir = str(run_dir)
        self.gpu_ids = list(par.get("gpu_ids", []))
        self.max_per_gpu = int(par.get("max_procs_per_gpu", 4))
        self.gpu_limit = float(par.get("gpu_mem_limit", 0.85))
        self.ram_limit = float(par.get("ram_limit", 0.80))
        self.settle = float(par.get("settle_seconds", 5))
        self.warmup = float(par.get("warmup_seconds", 40))
        self.est_gpu_mb = float(par.get("est_gpu_mem_gb", 1.8)) * 1024
        self.est_ram = float(par.get("est_ram_gb", 3.5)) * 2 ** 30
        self.max_cpu_procs = int(par.get("max_cpu_procs", 2))
        self.lock_path = par.get("lock_path", "/mnt/czy-data2/.eegbase_admission.lock")

    def snapshot(self):
        gpus = gpu_info() if self.gpu_ids else {}
        ws = list_workers()
        mem = gpu_proc_mem(gpus) if self.gpu_ids else {}
        vm = psutil.virtual_memory()
        return gpus, ws, mem, vm

    def _est_cache_path(self):
        return os.path.join("/mnt/czy-data2/.eegbase_est", (self.run_dir or "global").replace("/", "_") + ".json")

    def _load_est(self):
        try:
            import json
            with open(self._est_cache_path(), encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}

    def _save_est(self, mb):
        try:
            import json
            os.makedirs("/mnt/czy-data2/.eegbase_est", exist_ok=True)
            with open(self._est_cache_path(), "w", encoding="utf-8") as f:
                json.dump(dict(est_gpu_mb=mb), f)
        except Exception:
            pass

    def decide(self):
        """返回 (gpu_index 或 None, 说明)。gpu=-1 表示 CPU 进程。"""
        gpus, ws, mem, vm = self.snapshot()
        # 只按"本实验自己的 worker"估算;本实验暂时没有活着的 worker 时,用配置里的预估值(X 配置),不要被别的实验拉高
        mine = [w for w in ws if w.get("run_dir") == self.run_dir]
        obs_gpu = [mem[w["pid"]] for w in mine if w["pid"] in mem and w["age"] > self.warmup]
        prev = self._load_est().get("est_gpu_mb", 0)
        est_mb = max(self.est_gpu_mb, prev, 1.15 * max(obs_gpu)) if obs_gpu else max(self.est_gpu_mb, prev)
        if obs_gpu and est_mb > prev:
            self._save_est(est_mb)
        obs_rss = [w["rss"] for w in mine if w["age"] > self.warmup]
        est_ram = max(self.est_ram, 1.15 * max(obs_rss)) if obs_rss else self.est_ram
        young_ram = sum(max(0.0, est_ram - w["rss"]) for w in ws if w["age"] <= self.warmup)
        ram_frac = (vm.total - vm.available + young_ram + est_ram) / vm.total
        if ram_frac > self.ram_limit:
            return None, f"RAM projected {ram_frac:.2f} > {self.ram_limit}"
        if not self.gpu_ids:
            n = len(ws)
            return (-1, "cpu ok") if n < self.max_cpu_procs else (None, "cpu procs full")
        best, best_proj, why = None, 9, []
        for g in self.gpu_ids:
            if g not in gpus:
                continue
            info = gpus[g]
            mine = [w for w in ws if w["gpu"] == g]
            if len(mine) >= self.max_per_gpu:
                why.append(f"gpu{g}: {len(mine)} procs")
                continue
            reserved = sum(max(0.0, est_mb - mem.get(w["pid"], 0.0)) for w in mine if w["age"] <= self.warmup)
            proj = (info["used_mb"] + reserved + est_mb) / info["total_mb"]
            if proj > self.gpu_limit:
                why.append(f"gpu{g}: projected {proj:.2f} > {self.gpu_limit}")
                continue
            if proj < best_proj:
                best, best_proj = g, proj
        if best is None:
            return None, "; ".join(why) or "no gpu"
        return best, f"gpu{best} projected {best_proj:.2f}, ram projected {ram_frac:.2f}, est {est_mb:.0f}MB/{est_ram / 2**30:.1f}GB"

    def list_workers_ext(self):
        """给 runner 用: 列出所有 fold_worker(含不属于本进程的孤儿进程)。"""
        return list_workers()

    def status_line(self):
        gpus, ws, mem, vm = self.snapshot()
        gs = " ".join(f"gpu{i}={g['used_mb'] / g['total_mb']:.0%}/util{g['util']:.0f}%" for i, g in gpus.items())
        return f"{gs} | RAM {vm.percent:.0f}% | workers {len(ws)}"
