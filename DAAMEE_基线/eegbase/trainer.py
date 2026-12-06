"""单折训练器: 训练 -> 每轮评估 -> 按精度早停 -> 载入最佳权重 -> 测试 -> 落盘(csv/图/权重/预测/json)。

设计要点
  * 数据整块放 GPU,手动切 batch(不用 DataLoader,省内存和 CPU)。
  * 早停只看验证集精度(默认 val_acc): 连续 patience 轮没有比历史最佳高出 min_delta 就停止,且至少训练 min_epochs 轮。
    测试集每轮也评估并写进 history.csv,仅供你诊断拟合情况(曲线图里标明 "log only"),不参与任何选择。
  * 每轮还会用 eval 模式在训练集上完整评估一遍(train_*),与验证集曲线对比即可判断欠拟合 / 过拟合。
  * 模型输出可以是 logits 张量,也可以是含 'logits' 的 dict;损失由 losses.py 的 criterion(out, y, batch) 计算,
    后续加对比学习分支 / 新损失只需改模型输出与 criterion。
"""
import copy
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from .data.dataset import load_dataset
from .data.splits import make_folds
from .losses import build_loss
from .metrics import confusion, metrics_from_cm
from .models import build_model
from .plotting import plot_confusion, plot_fold
from .utils import Tee, dump_json, set_seed

NAN = float("nan")


def _to_gpu(X, idx, device, chunk=2048):
    idx = np.asarray(idx)
    out = torch.empty((len(idx), X.shape[1], X.shape[2]), dtype=torch.float32, device=device)
    for i in range(0, len(idx), chunk):
        sl = idx[i:i + chunk]
        out[i:i + len(sl)] = torch.from_numpy(np.ascontiguousarray(X[sl])).to(device)
    return out


def _logits(out):
    return out["logits"] if isinstance(out, dict) else out


@torch.no_grad()
def _predict(model, X, bs=512):
    model.eval()
    return torch.cat([_logits(model(X[i:i + bs])).float() for i in range(0, len(X), bs)], dim=0)


def _eval(model, X, y, n_classes, want_all=False):
    if X is None or len(X) == 0:
        return dict(loss=NAN, acc=NAN, macro_f1=NAN, bacc=NAN), None
    logits = _predict(model, X)
    loss = float(F.cross_entropy(logits, y))
    pred = logits.argmax(1)
    cm = confusion(y.cpu().numpy(), pred.cpu().numpy(), n_classes)
    m = metrics_from_cm(cm)
    row = dict(loss=loss, acc=m["acc"], macro_f1=m["macro_f1"], bacc=m["balanced_acc"])
    return row, (logits, cm, m) if want_all else None


def _build_optimizer(params, cfg):
    name = cfg.get("name", "adam").lower()
    lr, wd = float(cfg["lr"]), float(cfg.get("weight_decay", 0.0))
    if name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    if name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr, weight_decay=wd, momentum=float(cfg.get("momentum", 0.9)))
    raise ValueError(name)


def _build_scheduler(opt, cfg, max_epochs):
    name = cfg.get("name", "none").lower()
    if name == "none":
        return None
    if name == "plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            opt, mode="max", factor=float(cfg.get("factor", 0.5)), patience=int(cfg.get("patience", 4)),
            min_lr=float(cfg.get("min_lr", 1e-6)))
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs, eta_min=float(cfg.get("min_lr", 1e-6)))
    raise ValueError(name)


def train_fold(cfg, fold_id, run_dir):
    run_dir = Path(run_dir)
    t_start = time.time()
    ds = load_dataset(cfg["data"])
    fold = make_folds(ds, cfg["protocol"], cfg["seed"])[fold_id]
    fold_dir = run_dir / f"fold_{fold_id:02d}_{fold.name}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    log = Tee(fold_dir / "train.log")
    set_seed(cfg["seed"] + fold_id)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    tcfg = cfg["train"]
    n_classes = ds.n_classes

    Xtr = _to_gpu(ds.X, fold.train, device)
    ytr = torch.from_numpy(ds.y[fold.train]).long().to(device)
    has_val = len(fold.val) > 0
    Xva = _to_gpu(ds.X, fold.val, device) if has_val else None
    yva = torch.from_numpy(ds.y[fold.val]).long().to(device) if has_val else None
    Xte = _to_gpu(ds.X, fold.test, device)
    yte = torch.from_numpy(ds.y[fold.test]).long().to(device)
    sub_tr = torch.from_numpy(ds.meta["subject"][fold.train]).to(device)
    trial_tr = torch.from_numpy(ds.meta["trial"][fold.train]).to(device)
    gidx_tr = torch.from_numpy(fold.train).to(device)
    log(f"fold {fold_id} {fold.name}: train {len(fold.train)} val {len(fold.val)} test {len(fold.test)} | "
        f"train classes {np.bincount(ds.y[fold.train], minlength=n_classes).tolist()} "
        f"val {np.bincount(ds.y[fold.val], minlength=n_classes).tolist() if has_val else '-'} "
        f"test {np.bincount(ds.y[fold.test], minlength=n_classes).tolist()} | device {device}")

    model = build_model(cfg["model"], ds.n_chans, ds.n_times, n_classes).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    log(f"model {cfg['model']['name']} params={n_params:,}")
    class_counts = np.bincount(ds.y[fold.train], minlength=n_classes)
    criterion = build_loss(cfg["loss"], n_classes, class_counts)
    opt = _build_optimizer(model.parameters(), cfg["optim"])
    max_epochs = int(tcfg["max_epochs"])
    sched = _build_scheduler(opt, cfg.get("sched", {}), max_epochs)

    es = tcfg["early_stop"]
    monitor, patience, min_delta, min_epochs = es["monitor"], int(es["patience"]), float(es["min_delta"]), int(tcfg.get("min_epochs", 0))
    if not has_val and monitor.startswith("val_"):
        monitor = "train_acc" if tcfg.get("eval_train_pass", True) else "train_run_acc"
        log(f"WARNING: no validation windows in this fold, monitor falls back to {monitor}")
    bs = int(tcfg["batch_size"])
    clip = tcfg.get("grad_clip")
    eval_train = bool(tcfg.get("eval_train_pass", True))
    log_test = bool(tcfg.get("log_test_curve", True))

    history, best, best_state, best_epoch, bad = [], -1e9, None, 0, 0
    stop_reason, stop_epoch = "max_epochs", max_epochs
    n_tr = len(Xtr)
    for epoch in range(1, max_epochs + 1):
        t0 = time.time()
        model.train()
        perm = torch.randperm(n_tr, device=device)
        run_loss, run_corr, seen = 0.0, 0, 0
        for i in range(0, n_tr, bs):
            idx = perm[i:i + bs]
            if idx.numel() < 2:
                continue
            xb, yb = Xtr[idx], ytr[idx]
            out = model(xb)
            batch = dict(x=xb, y=yb, idx=gidx_tr[idx], subject=sub_tr[idx], trial=trial_tr[idx])
            loss, _ = criterion(out, yb, batch)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            opt.step()
            if hasattr(model, "apply_constraints"):
                model.apply_constraints()
            run_loss += float(loss.detach()) * idx.numel()
            run_corr += int((_logits(out).argmax(1) == yb).sum())
            seen += idx.numel()
        lr_now = opt.param_groups[0]["lr"]
        row = dict(epoch=epoch, lr=lr_now, train_run_loss=run_loss / max(seen, 1), train_run_acc=run_corr / max(seen, 1))
        if eval_train:
            r, _ = _eval(model, Xtr, ytr, n_classes)
            row.update({f"train_{k}": v for k, v in r.items()})
        else:
            row.update(train_loss=NAN, train_acc=NAN, train_macro_f1=NAN, train_bacc=NAN)
        r, _ = _eval(model, Xva, yva, n_classes)
        row.update({f"val_{k}": v for k, v in r.items()})
        if log_test:
            r, _ = _eval(model, Xte, yte, n_classes)
            row.update({f"test_{k}": v for k, v in r.items()})
        else:
            row.update(test_loss=NAN, test_acc=NAN, test_macro_f1=NAN, test_bacc=NAN)
        row["epoch_time"] = time.time() - t0

        cur = row[monitor if monitor in row else "train_run_acc"]
        improved = cur > best + min_delta
        if improved:
            best, best_epoch, bad = cur, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
        row["is_best"] = int(improved)
        history.append(row)
        if sched is not None:
            sched.step(cur) if cfg["sched"]["name"] == "plateau" else sched.step()
        if epoch == 1 or epoch % 5 == 0 or improved:
            log(f"ep {epoch:3d} lr {lr_now:.2e} | train(run) loss {row['train_run_loss']:.4f} acc {row['train_run_acc']:.3f} | "
                f"train(eval) acc {row['train_acc']:.3f} | val acc {row['val_acc']:.3f} f1 {row['val_macro_f1']:.3f} | "
                f"test acc {row['test_acc']:.3f} | best {best:.3f}@{best_epoch} bad {bad} {'*' if improved else ''}")
        if not np.isfinite(row["train_run_loss"]):
            stop_reason, stop_epoch = "nan_loss", epoch
            log("NaN loss -> stop")
            break
        if epoch >= min_epochs and bad >= patience:
            stop_reason, stop_epoch = "early_stop", epoch
            log(f"EARLY STOP at epoch {epoch}: no {monitor} improvement > {min_delta} for {patience} epochs (best {best:.4f} @ {best_epoch})")
            break
    if stop_reason == "max_epochs":
        log(f"reached max_epochs={max_epochs} without early stop (best {best:.4f} @ {best_epoch}) -> may be under-trained")

    h = pd.DataFrame(history)
    h.to_csv(fold_dir / "history.csv", index=False)
    torch.save(dict(state_dict=model.state_dict(), epoch=stop_epoch, fold=fold.name), fold_dir / "last.pt")
    if best_state is not None:
        model.load_state_dict(best_state)
    torch.save(dict(state_dict=best_state, epoch=best_epoch, fold=fold.name, model_cfg=cfg["model"], monitor=monitor,
                    best_value=best), fold_dir / "best.pt")

    # ---- 最佳权重上的最终评估 ----
    res = {}
    for name, X, y in [("train", Xtr, ytr), ("val", Xva, yva), ("test", Xte, yte)]:
        r, extra = _eval(model, X, y, n_classes, want_all=True)
        if extra is not None:
            logits, cm, m = extra
            res[name] = dict(m, loss=r["loss"], confusion=cm.tolist())
            if name == "test":
                prob = torch.softmax(logits, 1).cpu().numpy()
                np.savez(fold_dir / "test_predictions.npz", idx=fold.test, y_true=ds.y[fold.test],
                         y_pred=logits.argmax(1).cpu().numpy(), prob=prob.astype(np.float32),
                         subject=ds.meta["subject"][fold.test], trial=ds.meta["trial"][fold.test])
                plot_confusion(cm, ds.class_names, fold_dir / "confusion_matrix.png",
                               f"{fold.name} test acc {m['acc']:.3f} F1 {m['macro_f1']:.3f} (best-{monitor} weights)")
        else:
            res[name] = None
    last_row = history[-1]
    maj_tr = float(class_counts.max() / class_counts.sum())
    maj_te = res["test"]["majority_baseline"]
    train_acc_best = res["train"]["acc"]
    skill = (train_acc_best - maj_tr) / max(1 - maj_tr, 1e-9)
    tail = h["val_acc"].values[-10:] if has_val else h["train_acc"].values[-10:]
    trend = float(np.nanmean(tail[-5:]) - np.nanmean(tail[:5])) if len(tail) >= 10 else NAN
    result = dict(
        fold_id=fold_id, fold_name=fold.name, protocol=cfg["protocol"]["name"], model=cfg["model"]["name"],
        info=fold.info, n_train=len(fold.train), n_val=len(fold.val), n_test=len(fold.test), n_params=n_params,
        monitor=monitor, best_epoch=best_epoch, best_monitor_value=best, stop_epoch=stop_epoch,
        early_stopped=stop_reason == "early_stop", stop_reason=stop_reason, epochs_run=len(history),
        test=res["test"], val=res["val"], train_eval=res["train"],
        test_acc_last_epoch=last_row["test_acc"], test_acc_at_best_epoch=res["test"]["acc"],
        majority_baseline_train=maj_tr, majority_baseline_test=maj_te,
        diagnosis=dict(train_acc_at_best=train_acc_best, train_skill_vs_majority=skill,
                       train_bacc_at_best=res["train"]["balanced_acc"],
                       underfit_suspect=bool(skill < float(tcfg.get("underfit_skill_threshold", 0.4))),
                       train_val_gap=(train_acc_best - res["val"]["acc"]) if res["val"] else NAN,
                       val_trend_last10=trend, still_improving_at_stop=bool(np.isfinite(trend) and trend > 0.01 and stop_reason != "early_stop")),
        wall_seconds=time.time() - t_start,
        peak_gpu_mem_mb=(torch.cuda.max_memory_allocated() / 2 ** 20) if device.type == "cuda" else 0.0,
    )
    plot_fold(h, fold_dir, f"{cfg['exp_name']} | {fold.name}", chance=maj_te, best_epoch=best_epoch,
              stop_epoch=stop_epoch if stop_reason == "early_stop" else None)
    dump_json(result, fold_dir / "result.json")           # 最后写: 存在即代表该折完成
    log(f"DONE {fold.name}: test acc {res['test']['acc']:.4f} macroF1 {res['test']['macro_f1']:.4f} bacc {res['test']['balanced_acc']:.4f} "
        f"(majority {maj_te:.3f}) best_epoch {best_epoch} stop {stop_reason}@{stop_epoch} wall {result['wall_seconds']:.0f}s")
    return result
