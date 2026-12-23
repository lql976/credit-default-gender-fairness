"""基线训练、随机森林选参与按组重加权。"""

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score
from prepare import SEED, FEATURES


def xy(frame: pd.DataFrame, split: str) -> tuple[np.ndarray, np.ndarray]:
    """返回 (18 列特征, 标签)。性别只在评估和权重里用，这里刻意不取。"""
    part = frame.loc[frame["split"] == split]
    return part[FEATURES].to_numpy(dtype=float), part["default"].to_numpy(dtype=int)


def fit_lr(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: np.ndarray | None = None,
    C: float = 1.0,
    max_iter: int = 2_000,
) -> Pipeline:
    """逻辑回归固定管线。权重仅传入分类器，标准化保持一致。"""
    model = Pipeline(
        [
            ("scale", StandardScaler()),  # 只会在传入的 X（训练集）上 fit
            (
                "clf",
                LogisticRegression(
                    C=C,
                    solver="lbfgs",
                    max_iter=max_iter,
                    class_weight=None,
                    random_state=SEED,
                ),
            ),
        ]
    )
    model.fit(X, y, clf__sample_weight=sample_weight)
    return model


def training_weights(train):
    groups = ["SEX", "default"]
    counts = train.groupby(groups).size().rename("observed_n")
    if len(counts) != 4:
        raise ValueError("训练集需要包含性别与违约标签的四种组合。")

    table = counts.reset_index()
    sex_totals = table.groupby("SEX")["observed_n"].transform("sum")
    label_totals = table.groupby("default")["observed_n"].transform("sum")
    table["expected_n"] = sex_totals * label_totals / len(train)
    table["sample_weight"] = table["expected_n"] / table["observed_n"]

    weight_lookup = table.set_index(groups)["sample_weight"]
    weights = weight_lookup.reindex(pd.MultiIndex.from_frame(train[groups])).to_numpy()
    weighted_counts = train.assign(weight=weights).groupby(groups)["weight"].sum()
    table["weighted_n"] = weighted_counts.reindex(counts.index).to_numpy()
    np.testing.assert_allclose(
        table["weighted_n"], table["expected_n"], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(weights.sum(), len(train), rtol=0, atol=1e-9)
    return weights, table


def train_and_score(frame, out, jobs):
    """验证集选参后再计算最终测试集分数。分数沿用交付时的六位精度。"""
    x, y = xy(frame, "train")
    xv, yv = xy(frame, "validation")
    weights, counts = training_weights(frame[frame.split == "train"])
    counts.to_csv(out / "training_weights.csv", index=False)
    candidates = {}
    auc = {}
    for leaf in [1, 5, 10]:
        rf = RandomForestClassifier(
            n_estimators=500,
            max_features="sqrt",
            min_samples_leaf=leaf,
            random_state=SEED,
            n_jobs=jobs,
            class_weight=None,
        ).fit(x, y)
        candidates[leaf] = rf
        auc[leaf] = round(roc_auc_score(yv, rf.predict_proba(xv)[:, 1]), 6)

    best = max(k for k, score in auc.items() if max(auc.values()) - score < 0.002)
    pd.DataFrame(
        [
            {"min_samples_leaf": k, "validation_auc": v, "selected": k == best}
            for k, v in auc.items()
        ]
    ).to_csv(out / "rf_search.csv", index=False)
    models = {
        "lr": fit_lr(x, y),
        "rf": candidates[best],
        "lr_reweighted": fit_lr(x, y, sample_weight=weights),
    }
    del candidates
    parts = []
    for split in ("validation", "test"):
        features, _ = xy(frame, split)
        part = frame.loc[frame.split == split, ["ID", "split"]].copy()
        for name, clf in models.items():
            part[name] = np.round(clf.predict_proba(features)[:, 1], 6)
        parts.append(part)
    scores = pd.concat(parts, ignore_index=True)
    scores.to_csv(out / "scores.csv", index=False, float_format="%.6f")
    return scores
