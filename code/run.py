"""从原始数据复现论文中的模型、统计表和图形。"""

import argparse
import hashlib
import json
import platform
from pathlib import Path
from importlib.metadata import version

import numpy as np
import pandas as pd

from prepare import digest, prepare, require, FEATURES, SEED
from models import train_and_score
from audit import audit, TARGET, REPEATS

ROOT = Path(__file__).resolve().parent


def verify(out, scores, results):
    """参考摘要与计数只用于生成结果后的回归校验。"""
    reference = json.loads((ROOT / "reference.json").read_text("utf8"))
    hashes = {
        name: digest(ROOT / "source" / name)
        for name in ("taiwan_uci.csv", "SouthGermanCredit.asc")
    }
    hashes["splits.csv"] = digest(out / "splits.csv")
    canonical = scores.to_csv(index=False, float_format="%.6f", lineterminator="\n")
    hashes["scores"] = hashlib.sha256(canonical.encode("utf8")).hexdigest()
    report = {
        "python": platform.python_version(),
        "packages": {
            p: version(p) for p in ["numpy", "pandas", "scikit-learn", "matplotlib"]
        },
        "seed": SEED,
        "validation_target": TARGET,
        "bootstrap_repeats": REPEATS,
        "features": FEATURES,
        "sha256": hashes,
        "matches_reference": {k: v == reference[k] for k, v in hashes.items()},
    }
    (out / "run_info.json").write_text(json.dumps(report, indent=2), encoding="utf8")
    require(
        all(report["matches_reference"].values()),
        "文件或预测摘要不同，请对照 run_info.json 和软件版本",
    )
    np.testing.assert_array_equal(
        results[["TP", "FP", "TN", "FN"]].to_numpy(),
        [[578, 686, 2818, 418], [583, 632, 2872, 413], [575, 688, 2816, 421]],
    )
    np.testing.assert_allclose(
        results.threshold, [0.234016, 0.250841, 0.234692], rtol=0, atol=1e-10
    )
    np.testing.assert_allclose(results.validation_recall, TARGET)
    detail = pd.read_csv(out / "gender_audit_detail.csv")
    np.testing.assert_array_equal(detail.FP, [286, 400, 267, 365, 286, 402])
    changes = pd.read_csv(out / "changes.csv")
    require(
        changes.loc[changes.model == "lr_reweighted", "changed"].sum() == 17,
        "配对人数异常",
    )
    limits = pd.read_csv(out / "intervals.csv")[["lower_pp", "upper_pp"]]
    np.testing.assert_allclose(
        limits, [[-2.198, 2.623], [-0.528, 0.361]], atol=0.0005, rtol=0
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "results", help="输出目录")
    parser.add_argument("--jobs", type=int, default=2, help="随机森林并行数")
    parser.add_argument("--no-plots", action="store_true", help="仅输出统计结果")
    args = parser.parse_args()
    out = args.out.resolve()
    require(
        out not in (ROOT, ROOT / "source", ROOT / "reference"), "请指定独立结果目录"
    )
    prepare(ROOT / "source", out)
    frame = pd.read_csv(out / "taiwan_clean.csv")
    scores = train_and_score(frame, out, args.jobs)
    results = audit(frame, scores, out)
    if not args.no_plots:
        from plots import plot

        plot(out)
    print(results.to_string(index=False))
    verify(out, scores, results)
    print("复核通过。输出目录", out)


if __name__ == "__main__":
    main()
