"""作图(matplotlib Agg,标签用英文,服务器没有中文字体)。"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

COLORS = {"train": "#1f77b4", "val": "#2ca02c", "test": "#d62728", "train_run": "#9ecae1"}


def _vline(ax, best_epoch, stop_epoch):
    if best_epoch:
        ax.axvline(best_epoch, color="k", ls="--", lw=1, label=f"best epoch {best_epoch}")
    if stop_epoch:
        ax.axvline(stop_epoch, color="gray", ls=":", lw=1, label=f"stop epoch {stop_epoch}")


def _plot_metric(ax, h, metric, title, chance=None, best_epoch=None, stop_epoch=None, ylabel=None):
    e = h["epoch"].values
    specs = [("train_run_" + metric, "train (running, dropout on)", COLORS["train_run"], "-"),
             ("train_" + metric, "train (eval mode)", COLORS["train"], "-"),
             ("val_" + metric, "val (early-stop monitor)", COLORS["val"], "-"),
             ("test_" + metric, "test (log only, not used for selection)", COLORS["test"], "-")]
    for col, lab, c, ls in specs:
        if col in h.columns and not np.all(np.isnan(h[col].values.astype(float))):
            ax.plot(e, h[col].values, color=c, ls=ls, lw=1.4, label=lab)
    if chance is not None:
        ax.axhline(chance, color="gray", lw=1, ls="-.", label=f"majority/chance {chance:.3f}")
    _vline(ax, best_epoch, stop_epoch)
    ax.set_title(title)
    ax.set_xlabel("epoch")
    ax.set_ylabel(ylabel or metric)
    ax.grid(alpha=0.3)


def plot_fold(h, fold_dir, title, chance=None, best_epoch=None, stop_epoch=None):
    """每折: 单独的 loss / acc / f1 图 + 总览图。h 是 history DataFrame。"""
    fold_dir = str(fold_dir)
    singles = [("loss", "Loss (cross-entropy)"), ("acc", "Accuracy"), ("macro_f1", "Macro-F1"),
               ("bacc", "Balanced accuracy")]
    for metric, ttl in singles:
        fig, ax = plt.subplots(figsize=(7.5, 4.6))
        if metric == "loss":
            ax.plot(h["epoch"], h["train_run_loss"], color=COLORS["train_run"], lw=1.4, label="train objective (running)")
            for k in ["train", "val", "test"]:
                if f"{k}_loss" in h and not np.all(np.isnan(h[f"{k}_loss"].values.astype(float))):
                    ax.plot(h["epoch"], h[f"{k}_loss"], color=COLORS[k], lw=1.4, label=f"{k} CE (eval mode)")
            _vline(ax, best_epoch, stop_epoch)
            ax.set_title(f"{title}\n{ttl}")
            ax.set_xlabel("epoch")
            ax.set_ylabel("loss")
            ax.grid(alpha=0.3)
        else:
            _plot_metric(ax, h, metric, f"{title}\n{ttl}", chance if metric == "acc" else None, best_epoch, stop_epoch)
        ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False)
        fig.tight_layout()
        fig.savefig(f"{fold_dir}/curve_{metric}.png", dpi=130, bbox_inches="tight")
        plt.close(fig)
    fig, axs = plt.subplots(2, 3, figsize=(17, 8.5))
    axs = axs.ravel()
    axs[0].plot(h["epoch"], h["train_run_loss"], color=COLORS["train_run"], label="train objective (running)")
    for k in ["train", "val", "test"]:
        if f"{k}_loss" in h and not np.all(np.isnan(h[f"{k}_loss"].values.astype(float))):
            axs[0].plot(h["epoch"], h[f"{k}_loss"], color=COLORS[k], label=f"{k} CE")
    _vline(axs[0], best_epoch, stop_epoch)
    axs[0].set_title("Loss")
    axs[0].set_xlabel("epoch")
    axs[0].grid(alpha=0.3)
    _plot_metric(axs[1], h, "acc", "Accuracy", chance, best_epoch, stop_epoch)
    _plot_metric(axs[2], h, "macro_f1", "Macro-F1", None, best_epoch, stop_epoch)
    _plot_metric(axs[3], h, "bacc", "Balanced accuracy", None, best_epoch, stop_epoch)
    axs[4].plot(h["epoch"], h["lr"], color="purple")
    axs[4].set_yscale("log")
    axs[4].set_title("Learning rate")
    axs[4].set_xlabel("epoch")
    axs[4].grid(alpha=0.3)
    axs[5].plot(h["epoch"], h["epoch_time"], color="brown")
    axs[5].set_title("Seconds per epoch")
    axs[5].set_xlabel("epoch")
    axs[5].grid(alpha=0.3)
    handles, labels, seen = [], [], set()
    for a in (axs[0], axs[1]):
        for hd, lb in zip(*a.get_legend_handles_labels()):
            if lb not in seen:
                seen.add(lb)
                handles.append(hd)
                labels.append(lb)
    fig.legend(handles, labels, loc="lower center", ncol=4, fontsize=8, frameon=False)
    fig.suptitle(title)
    fig.tight_layout(rect=[0, 0.07, 1, 0.96])
    fig.savefig(f"{fold_dir}/curves_overview.png", dpi=110)
    plt.close(fig)


def plot_confusion(cm, class_names, path, title):
    cm = np.asarray(cm, dtype=float)
    norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(1.2 * n + 3, 1.0 * n + 2.6))
    im = ax.imshow(norm, vmin=0, vmax=1, cmap="Blues")
    for i in range(n):
        for j in range(n):
            ax.text(j, i, f"{int(cm[i, j])}\n{norm[i, j]:.2f}", ha="center", va="center", fontsize=8,
                    color="white" if norm[i, j] > 0.55 else "black")
    ax.set_xticks(range(n))
    ax.set_yticks(range(n))
    ax.set_xticklabels(class_names, rotation=30, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title, fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_summary(df, histories, run_dir, title, class_names, pooled_cm, chance_mean=None):
    """全部折的汇总图: 每折精度柱状图、箱线图、平均曲线、best epoch 直方图、汇总混淆矩阵。"""
    run_dir = str(run_dir)
    x = np.arange(len(df))
    fig, ax = plt.subplots(figsize=(max(8, 0.34 * len(df) + 3), 4.8))
    ax.bar(x, df["test_acc"], color="#4c78a8", label="test acc")
    ax.plot(x, df["majority_baseline"], "k_", ms=10, label="majority-class baseline")
    ax.axhline(df["test_acc"].mean(), color="r", ls="--", label=f"mean acc {df['test_acc'].mean():.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(df["fold_name"], rotation=75, ha="right", fontsize=7)
    ax.set_ylabel("test accuracy")
    ax.set_title(title)
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"{run_dir}/summary_acc_per_fold.png", dpi=130)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 4.2))
    for ax, col in zip(axs, ["test_acc", "test_macro_f1", "test_balanced_acc"]):
        ax.boxplot(df[col].dropna(), vert=True, showmeans=True)
        ax.scatter(np.random.RandomState(0).normal(1, 0.04, len(df)), df[col], s=12, alpha=0.6)
        ax.set_title(f"{col}  mean={df[col].mean():.3f} std={df[col].std():.3f}", fontsize=9)
        ax.set_xticks([])
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(f"{run_dir}/summary_box.png", dpi=130)
    plt.close(fig)

    if histories:
        L = max(len(h) for h in histories)
        fig, axs = plt.subplots(1, 2, figsize=(13, 4.6))
        for ax, metric, ttl in [(axs[0], "acc", "Accuracy (mean ± std over folds)"), (axs[1], "loss", "Loss CE (mean ± std)")]:
            for k in ["train", "val", "test"]:
                M = np.full((len(histories), L), np.nan)
                for i, h in enumerate(histories):
                    col = f"{k}_{metric}"
                    if col in h:
                        M[i, :len(h)] = h[col].values
                if np.all(np.isnan(M)):
                    continue
                mu = np.nanmean(M, axis=0)
                sd = np.nanstd(M, axis=0)
                ax.plot(np.arange(1, L + 1), mu, color=COLORS[k], label=f"{k} (n folds still running shown by fading std)")
                ax.fill_between(np.arange(1, L + 1), mu - sd, mu + sd, color=COLORS[k], alpha=0.15)
            ax.set_title(ttl)
            ax.set_xlabel("epoch")
            ax.grid(alpha=0.3)
        axs[0].legend(fontsize=7)
        fig.suptitle(title)
        fig.tight_layout()
        fig.savefig(f"{run_dir}/summary_mean_curves.png", dpi=130)
        plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(df["best_epoch"], bins=min(20, max(5, len(df) // 2)), color="#72b7b2", edgecolor="k")
    ax.set_title(f"best epoch distribution (early stopped {int(df['early_stopped'].sum())}/{len(df)} folds)")
    ax.set_xlabel("best epoch")
    fig.tight_layout()
    fig.savefig(f"{run_dir}/summary_best_epoch_hist.png", dpi=130)
    plt.close(fig)

    plot_confusion(pooled_cm, class_names, f"{run_dir}/summary_confusion_pooled.png",
                   f"{title}\npooled over all test folds")
