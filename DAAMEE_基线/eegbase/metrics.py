"""分类指标(基于混淆矩阵,行=真实类,列=预测类)。"""
import numpy as np


def confusion(y_true, y_pred, n_classes):
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    return np.bincount(n_classes * y_true + y_pred, minlength=n_classes ** 2).reshape(n_classes, n_classes)


def metrics_from_cm(cm):
    cm = np.asarray(cm, dtype=np.float64)
    n = cm.sum()
    tp = np.diag(cm)
    support = cm.sum(axis=1)
    pred_n = cm.sum(axis=0)
    recall = np.divide(tp, support, out=np.zeros_like(tp), where=support > 0)
    prec = np.divide(tp, pred_n, out=np.zeros_like(tp), where=pred_n > 0)
    f1 = np.divide(2 * prec * recall, prec + recall, out=np.zeros_like(tp), where=(prec + recall) > 0)
    present = support > 0
    return dict(
        acc=float(tp.sum() / n) if n else float("nan"),
        macro_f1=float(f1[present].mean()) if present.any() else float("nan"),
        weighted_f1=float((f1 * support).sum() / n) if n else float("nan"),
        balanced_acc=float(recall[present].mean()) if present.any() else float("nan"),
        per_class_precision=prec.tolist(), per_class_recall=recall.tolist(), per_class_f1=f1.tolist(),
        support=support.astype(int).tolist(), n=int(n),
        majority_baseline=float(support.max() / n) if n else float("nan"),
    )
