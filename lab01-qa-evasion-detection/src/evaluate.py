"""从逐题预测和官方测试标签独立核算各模型，可与重启后的预测逐字节对照。"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from baseline import ROOT, load_split


def check(directory, data_dir, compare_dir):
    summary = json.loads((directory / "metrics.json").read_text(encoding="utf-8"))
    labels = summary["labels"]
    expected = [(x["id"], x["label"]) for x in load_split(data_dir, "test")]
    for model, recorded in summary["models"].items():
        filename = "predictions.csv" if model == summary["primary_model"] else f"predictions_{model}.csv"
        path = directory / filename
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        if [(row["id"], row["gold"]) for row in rows] != expected:
            raise ValueError(f"{filename}: 行序、ID 或金标与官方测试集不同")
        gold = [row["gold"] for row in rows]
        pred = [row["prediction"] for row in rows]
        proba = np.array([[float(row[f"p_{label}"]) for label in labels] for row in rows])
        if not np.all((proba >= 0) & (proba <= 1)):
            raise ValueError(f"{filename}: 有类别概率超出 [0,1]")
        # 冻结向量分类器的 softmax 为 float32，允许求和与 1 相差数个机器精度。
        np.testing.assert_allclose(proba.sum(axis=1), 1, atol=3 * np.finfo(np.float32).eps, rtol=0)
        np.testing.assert_allclose([float(row["probability"]) for row in rows],
                                   proba.max(axis=1), rtol=0, atol=1e-12)
        np.testing.assert_allclose([proba[i, labels.index(label)] for i, label in enumerate(pred)],
                                   proba.max(axis=1), rtol=0, atol=1e-12)
        p, r, f, support = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
        calculated = [accuracy_score(gold, pred), p.mean(), r.mean(), f.mean()]
        np.testing.assert_allclose(calculated, [recorded[name] for name in
                                   ["accuracy", "macro_precision", "macro_recall", "macro_f1"]])
        for i, label in enumerate(labels):
            category = recorded["classification_report"][label]
            np.testing.assert_allclose([p[i], r[i], f[i], support[i]],
                                       [category[k] for k in ("precision", "recall", "f1-score", "support")])
        np.testing.assert_array_equal(confusion_matrix(gold, pred, labels=labels),
                                      recorded["confusion_matrix"])
        blob = path.read_bytes()
        if compare_dir and (compare_dir / filename).read_bytes() != blob:
            raise ValueError(f"{filename}: 两轮预测文件内容不同")
        print(f"{model:24s} n={len(rows)}  sha256={hashlib.sha256(blob).hexdigest()}")
    if compare_dir:
        print("两次独立进程生成的全部预测文件逐字节一致。")
    print("官方测试标签、样本顺序、类别概率、总体与类别级指标、混淆矩阵已核对。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "qevasion")
    parser.add_argument("--compare-dir", type=Path, help="另一次完整运行的输出目录")
    args = parser.parse_args()
    check(args.output_dir, args.data_dir, args.compare_dir)
