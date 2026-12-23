"""Prepare the fixed Taiwan credit-card dataset and audit the South German file."""

import csv
import hashlib
import json
from collections import Counter


SEED = 42
SPLITS = (("train", 70), ("validation", 15), ("test", 15))
PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
BILLS = [f"BILL_AMT{i}" for i in range(1, 7)]
PAYMENTS = [f"PAY_AMT{i}" for i in range(1, 7)]
FEATURES = PAY + BILLS + PAYMENTS
RAW_NAMES = [
    "ID",
    "LIMIT_BAL",
    "SEX",
    "EDUCATION",
    "MARRIAGE",
    "AGE",
    *FEATURES,
    "default",
]
RAW_HEADER = ["ID", *(f"X{i}" for i in range(1, 24)), "Y"]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(columns)
        writer.writerows(rows)


def load_taiwan(path):
    records = {}
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.reader(stream)
        require(next(reader) == RAW_HEADER, "Unexpected UCI Taiwan CSV header")
        for line, cells in enumerate(reader, start=2):
            require(
                len(cells) == len(RAW_HEADER), f"Invalid column count at line {line}"
            )
            try:
                values = dict(zip(RAW_NAMES, map(int, cells)))
            except ValueError as exc:
                raise ValueError(
                    f"Missing or non-integer value at line {line}"
                ) from exc
            sample_id = values["ID"]
            require(sample_id not in records, f"Duplicate ID {sample_id}")
            require(values["SEX"] in (1, 2), f"Invalid sex code at ID {sample_id}")
            require(values["default"] in (0, 1), f"Invalid label at ID {sample_id}")
            records[sample_id] = values
    require(set(records) == set(range(1, 30001)), "Expected the 30,000 original IDs")
    return records


def fixed_split(records):
    strata = []
    for sex in (1, 2):
        for label in (0, 1):
            ids = [
                i
                for i, row in records.items()
                if (row["SEX"], row["default"]) == (sex, label)
            ]
            ids.sort(key=lambda i: (hashlib.sha256(f"{SEED}:{i}".encode()).digest(), i))
            strata.append(ids)
    assigned = {}
    remaining_percent = 100
    for split, percent in SPLITS:
        total = len(records) * percent // 100
        products = [len(ids) * percent for ids in strata]
        quota = [product // remaining_percent for product in products]
        order = sorted(
            range(len(strata)), key=lambda j: (-(products[j] % remaining_percent), j)
        )
        for j in order[: total - sum(quota)]:
            quota[j] += 1
        for j, size in enumerate(quota):
            assigned.update((i, split) for i in strata[j][:size])
            strata[j] = strata[j][size:]
        remaining_percent -= percent
    require(set(assigned) == set(records), "Split coverage failed")
    return assigned


def audit_german(path, out):
    with path.open(encoding="utf-8-sig") as stream:
        header = next(stream).split()
        require(
            len(header) == 21 and {"famges", "kredit"} <= set(header),
            "Invalid German header",
        )
        rows = [tuple(map(int, line.split())) for line in stream]
    require(
        len(rows) == 1000 and all(len(row) == 21 for row in rows),
        "Invalid German row shape",
    )
    counts = Counter(
        (row[header.index("famges")], row[header.index("kredit")]) for row in rows
    )
    require(
        all(code in (1, 2, 3, 4) and label in (0, 1) for code, label in counts),
        "Unexpected German group or label code",
    )
    require(
        sum(n for (_, label), n in counts.items() if label == 1) == 700,
        "Unexpected German credit label counts",
    )
    write_csv(
        out / "german_code_counts.csv",
        ["famges", "bad_credit", "good_credit", "total"],
        [
            (code, counts[code, 0], counts[code, 1], counts[code, 0] + counts[code, 1])
            for code in range(1, 5)
        ],
    )
    return {"rows": len(rows), "missing_cells": 0, "sha256": digest(path)}


def prepare(source, out):
    """核验输入，生成固定划分、行为特征、分组计数与数据质量记录。"""
    taiwan = source / "taiwan_uci.csv"
    german = source / "SouthGermanCredit.asc"
    records = load_taiwan(taiwan)
    assigned = fixed_split(records)
    ids = sorted(records)
    counts = Counter(
        (assigned[i], records[i]["SEX"], records[i]["default"]) for i in ids
    )
    split_sizes = Counter(assigned.values())
    require(
        split_sizes == {"train": 21000, "validation": 4500, "test": 4500},
        f"Unexpected split sizes: {split_sizes}",
    )
    require(
        sum(n for (_, _, label), n in counts.items() if label == 1) == 6636,
        "Unexpected Taiwan default label count",
    )
    out.mkdir(parents=True, exist_ok=True)
    german_audit = audit_german(german, out)
    write_csv(out / "splits.csv", ["ID", "split"], [(i, assigned[i]) for i in ids])
    write_csv(
        out / "taiwan_clean.csv",
        ["ID", "split", "SEX", "default", *FEATURES],
        [
            (
                i,
                assigned[i],
                records[i]["SEX"],
                records[i]["default"],
                *(records[i][name] for name in FEATURES),
            )
            for i in ids
        ],
    )
    summary = []
    for split in ("all", *(name for name, _ in SPLITS)):
        for sex in (1, 2, "all"):
            nondefault = sum(
                n
                for (s, g, y), n in counts.items()
                if split in ("all", s) and sex in ("all", g) and y == 0
            )
            default = sum(
                n
                for (s, g, y), n in counts.items()
                if split in ("all", s) and sex in ("all", g) and y == 1
            )
            summary.append((split, sex, nondefault, default, nondefault + default))
    write_csv(
        out / "sample_counts.csv",
        ["split", "SEX", "nondefault_n", "default_n", "total_n"],
        summary,
    )

    audit = {
        "seed": SEED,
        "split_sizes": dict(split_sizes),
        "taiwan": {
            "rows": len(ids),
            "missing_cells": 0,
            "duplicate_ids": 0,
            "sha256": digest(taiwan),
            "extra_education_codes": {
                code: sum(records[i]["EDUCATION"] == code for i in ids)
                for code in (0, 5, 6)
            },
            "extra_marriage_code_0": sum(records[i]["MARRIAGE"] == 0 for i in ids),
            "repayment_codes": {
                name: sorted({records[i][name] for i in ids}) for name in PAY
            },
            "negative_bill_cells": {
                name: sum(records[i][name] < 0 for i in ids) for name in BILLS
            },
        },
        "german": german_audit,
    }
    (out / "quality_checks.json").write_text(
        json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"Prepared {len(ids)} IDs: {dict(split_sizes)}")
