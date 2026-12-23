"""在验证集选阈值，在测试集进行分组评价、名单配对和分层自助抽样。"""

from itertools import product
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from prepare import require, SEED
from metrics import calculate_metrics

MODELS = ["lr", "rf", "lr_reweighted"]
TARGET = 0.60
REPEATS = 10000


def validation_curve(frame, model):
    """按唯一分数归并同分客户。累计计数等价于对所有分数应用 >= 阈值。"""
    positive = frame.default.eq(1)
    data = pd.DataFrame(
        {
            "threshold": frame[model],
            "overall_TPR": positive.astype(int),
            "FPR_male": ((~positive) & frame.SEX.eq(1)).astype(int),
            "FPR_female": ((~positive) & frame.SEX.eq(2)).astype(int),
        }
    )
    counts = data.groupby("threshold").sum().sort_index(ascending=False)
    rates = counts.cumsum() / counts.sum()
    rates["FPR_gap"] = (rates.FPR_male - rates.FPR_female).abs()
    rates["model"] = model
    return rates.reset_index()


def paired_changes(test, out):
    """同一 ID 的标记配对。正类中解除预警会增加漏报。"""
    changes = []
    for other in MODELS[1:]:
        for (sex, y), part in test.groupby(["SEX", "default"]):
            diff = part[other].astype(int) - part.lr.astype(int)
            changes.append(
                dict(
                    model=other,
                    SEX=sex,
                    default=y,
                    removed=(diff < 0).sum(),
                    added=(diff > 0).sum(),
                    net=diff.sum(),
                    changed=(diff != 0).sum(),
                )
            )
    pd.DataFrame(changes).to_csv(out / "changes.csv", index=False)


def bootstrap(test, out):
    """按未违约客户性别分层。同一人的三项标记始终一起抽取。"""
    rng = np.random.default_rng(SEED)
    patterns = np.array(list(product([0, 1], repeat=3)))
    rates, observed, rows = [], [], []
    for sex in (1, 2):
        z = test.loc[(test.default == 0) & (test.SEX == sex), MODELS].to_numpy(
            dtype=int
        )
        # 以三位二进制数表示三套模型的预警组合。压缩为八种模式以降低内存占用。
        counts = np.bincount(z @ np.array([4, 2, 1]), minlength=8)
        rows.append({"SEX": sex, **{format(i, "03b"): n for i, n in enumerate(counts)}})
        keep = counts > 0
        draws = rng.multinomial(len(z), counts[keep] / len(z), size=REPEATS)
        rates.append(draws @ patterns[keep] / len(z) * 100)
        observed.append(z.mean(axis=0) * 100)
    pd.DataFrame(rows).to_csv(out / "patterns.csv", index=False)
    gaps = np.abs(rates[0] - rates[1])
    point = np.abs(observed[0] - observed[1])
    lo, hi = np.quantile(gaps[:, 1:] - gaps[:, [0]], [0.025, 0.975], axis=0)
    pd.DataFrame(
        dict(model=MODELS[1:], delta_pp=point[1:] - point[0], lower_pp=lo, upper_pp=hi)
    ).to_csv(out / "intervals.csv", index=False)


def audit(frame, scores, out):
    truth = frame.loc[frame.split != "train", ["ID", "split", "SEX", "default"]]
    data = truth.merge(
        scores, on=["ID", "split"], how="outer", validate="one_to_one", indicator=True
    )
    require(
        data.ID.is_unique and data._merge.eq("both").all(), "预测与原始 ID 或划分不一致"
    )
    require(
        data[MODELS].ge(0).all().all() and data[MODELS].le(1).all().all(),
        "预测分数不合法",
    )
    val = data[data.split == "validation"].copy()
    test = data[data.split == "test"].copy()
    require(len(test) == len(val) == 4500, "验证集或测试集行数不符合预期")
    flags = test[["ID", "default", "SEX"]].copy()
    overall, detail, curves, sensitivity = [], [], [], []
    for model in MODELS:
        curve = validation_curve(val, model)
        curves.append(curve)
        selected = curve[curve.overall_TPR >= TARGET].iloc[0]
        for target in (0.50, 0.55, TARGET, 0.65, 0.70):
            point = curve[curve.overall_TPR >= target].iloc[0]
            sensitivity.append(
                dict(
                    model=model,
                    target=target,
                    threshold=point.threshold,
                    recall=point.overall_TPR,
                    gap_pp=point.FPR_gap * 100,
                )
            )
        flags[model] = test[model] >= selected.threshold
        groups = []
        for sex in (1, 2):
            mask = test.SEX == sex
            groups.append(
                calculate_metrics(test.loc[mask, "default"], flags.loc[mask, model])
            )
            detail.append(dict(model=model, SEX=sex, **groups[-1]))
        total = calculate_metrics(test.default, flags[model])
        for key in ["TP", "FP", "TN", "FN"]:
            require(sum(g[key] for g in groups) == total[key], "分组计数不匹配")
        overall.append(
            dict(
                model=model,
                threshold=selected.threshold,
                validation_recall=selected.overall_TPR,
                validation_auc=roc_auc_score(val.default, val[model]),
                test_auc=roc_auc_score(test.default, test[model]),
                **total,
                flagged=total["TP"] + total["FP"],
                precision=total["TP"] / (total["TP"] + total["FP"]),
                FPR_gap_pp=abs(groups[0]["FPR"] - groups[1]["FPR"]) * 100,
                TPR_gap_pp=abs(groups[0]["TPR"] - groups[1]["TPR"]) * 100,
            )
        )
    pd.concat(curves).to_csv(out / "threshold_curve_data.csv", index=False)
    pd.DataFrame(sensitivity).to_csv(out / "sensitivity.csv", index=False)
    pd.DataFrame(detail).to_csv(out / "gender_audit_detail.csv", index=False)
    results = pd.DataFrame(overall)
    results.to_csv(out / "overall.csv", index=False)
    paired_changes(flags, out)
    bootstrap(flags, out)
    return results
