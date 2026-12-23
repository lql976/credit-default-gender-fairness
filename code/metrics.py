import numpy as np


def confusion_counts(y_true, y_pred):
    """返回 TP、FP、TN、FN；1=违约，0=未违约。"""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true 与 y_pred 长度不一致")
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return {"TP": tp, "FP": fp, "TN": tn, "FN": fn}


def calculate_metrics(y_true, y_pred):
    """计算组内人数、混淆矩阵、FPR、TPR、高风险标记率。"""
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    c = confusion_counts(y_true, y_pred)
    n = len(y_true)
    actual_nondefault = c["FP"] + c["TN"]
    actual_default = c["TP"] + c["FN"]
    fpr = c["FP"] / actual_nondefault if actual_nondefault else np.nan
    tpr = c["TP"] / actual_default if actual_default else np.nan
    flag_rate = (c["TP"] + c["FP"]) / n if n else np.nan
    return {
        "n": n,
        "actual_nondefault_n": actual_nondefault,
        "actual_default_n": actual_default,
        **c,
        "FPR": fpr,
        "TPR": tpr,
        "flag_rate": flag_rate,
    }
