"""只用标准库复算所有预测的 Accuracy、Macro-F1，并逐行对照实验一。"""

import csv
import gzip
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT.parent / "lab01-qa-evasion-detection/outputs/transfer/predictions.csv"
MODELS = ("target_baseline", "adapted_coverage")
LABELS = ("entailment", "not_entailment")


def compare(before: dict, after: dict, title: str) -> None:
    """两轮总分接近时，另算哪些题目改变了判断。"""
    corrected = lost = 0
    for key, (gold, old) in before.items():
        new = after[key][1]
        corrected += old != gold and new == gold
        lost += old == gold and new != gold
    print(f"{title}，共 {corrected + lost} 题改变判断，改对 {corrected} 题，改错 {lost} 题。")


def verify(output: Path) -> None:
    if not __debug__:
        raise RuntimeError("请勿用 -O 跳过校验")
    data = json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    rows = defaultdict(dict)
    with gzip.open(output / "predictions.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (int(row["percent"]), int(row["seed"]) if row["seed"] else None, row["model"])
            assert row["id"] not in rows[key] and row["prediction"] in LABELS
            assert 0.5 <= float(row["probability"]) <= 1
            rows[key][row["id"]] = (row["gold"], row["prediction"])
    runs = {(r["percent"], r["seed"]): r for r in data["runs"]}
    expected = {(p, s) for p in (10, 30) for s in (42, 43, 44)} | {(100, None)}
    assert set(runs) == expected and len(data["runs"]) == 7
    assert set(rows) == {(p, s, m) for p, s in expected for m in MODELS}
    ref = {m: {} for m in MODELS}
    with REFERENCE.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            if row["model"] in ref:
                ref[row["model"]][row["id"]] = (row["gold"], row["prediction"])
    for (pct, seed, model), predictions in rows.items():
        assert len(predictions) == 5463
        assert all(ref[model][i][0] == g for i, (g, _) in predictions.items())
        counts = Counter(predictions.values())
        a, b = LABELS
        wrong = counts[a, b] + counts[b, a]
        f1 = sum(counts[y, y] / (2 * counts[y, y] + wrong) for y in LABELS)
        run = runs[pct, seed]
        assert run["n"] == round(104743 * pct / 100)
        assert math.isclose(1 - wrong / 5463, run[model]["accuracy"], abs_tol=1e-12)
        assert math.isclose(f1, run[model]["macro_f1"], abs_tol=1e-12)
        if pct == 100:
            assert predictions == ref[model]
    print("7 个训练子集 × 2 种模型 × 5,463 条验证样本，76,482 条预测的标签、准确率和 Macro-F1 复核通过。")
    print("全量两模型的 10,926 条预测与实验一逐条一致。")
    assert [s["percent"] for s in data["summary"]] == [10, 30, 100]
    for item in data["summary"]:
        batch = [v for (pct, _), v in runs.items() if pct == item["percent"]]
        for name in ("accuracy", "macro_f1"):
            for r in batch:
                assert math.isclose(r["gain"][name], r[MODELS[1]][name] - r[MODELS[0]][name])
            for m in (*MODELS, "gain"):
                xs = [r[m][name] for r in batch]
                assert mean(xs) == item[m][name]["mean"]
                assert (stdev(xs) if len(xs) > 1 else None) == item[m][name]["sample_sd"]
    print("三个比例下的配对增益、均值与样本标准差复核通过。全量仅跑一次，不估计标准差。")
    full = rows[100, None, "adapted_coverage"]
    compare(rows[100, None, "target_baseline"], full, "全量训练加覆盖率")
    for seed in (42, 43, 44):
        compare(rows[10, seed, "adapted_coverage"], full, f"覆盖率模型 10% 到全量（种子 {seed}）")


if __name__ == "__main__":
    verify(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "outputs")
