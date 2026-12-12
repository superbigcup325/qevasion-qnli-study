"""核对逐题预测，计算同源访谈与长回答分组表现，绘出句向量拼接模型的混淆矩阵。"""

import argparse
import json
from pathlib import Path

import matplotlib
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from eda import ROOT, normalized

matplotlib.use("Agg")
import matplotlib.pyplot as plt

LABELS = ["Ambivalent", "Clear Reply", "Clear Non-Reply"]


def score_group(frame):
    correct = int((frame["gold"] == frame["prediction"]).sum())
    return {"rows": len(frame), "correct": correct,
            "accuracy": accuracy_score(frame["gold"], frame["prediction"]),
            "macro_f1": f1_score(frame["gold"], frame["prediction"], labels=LABELS,
                                 average="macro", zero_division=0),
            "support": frame["gold"].value_counts().to_dict()}


def matrix_chart(matrix, output):
    fig, ax = plt.subplots(figsize=(6.1, 3.65), layout="constrained")
    ax.imshow(matrix, cmap="Blues")
    for i, row in enumerate(matrix):
        for j, value in enumerate(row):
            ax.text(j, i, str(value), ha="center", va="center", fontsize=14,
                    color="white" if value > matrix.max() * .55 else "#132738")
    ax.set_xticks(range(3), LABELS)
    ax.set_yticks(range(3), LABELS)
    ax.set_xlabel("Prediction")
    ax.set_ylabel("Gold label")
    ax.tick_params(length=0)
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/qevasion")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    train = pd.read_parquet(args.data / "train.parquet")
    test = pd.read_parquet(args.data / "test.parquet").reset_index(drop=True)
    test["id"] = "test-" + test.index.astype(str)
    predictions = pd.read_csv(args.output / "predictions_bge_concat.csv")
    data = test.merge(predictions, on="id", how="left", validate="one_to_one")
    if len(predictions) != len(test) or not data["gold"].eq(data["clarity_label"]).all():
        raise ValueError("逐行预测和官方测试集的 ID 或标签不符")
    if not data["prediction"].isin(LABELS).all():
        raise ValueError("预测中含未知标签")
    known_url = normalized(data["url"]).isin(normalized(train["url"]))
    train_median = train["interview_answer"].str.split().str.len().median()
    long_answer = data["interview_answer"].str.split().str.len() > train_median
    groups = {"seen_url": known_url, "unseen_url": ~known_url,
              "above_train_median_words": long_answer, "at_most_train_median_words": ~long_answer}
    matrix = confusion_matrix(data["gold"], data["prediction"], labels=LABELS)
    result = {"model": "bge_concat", "label_order": LABELS, "confusion_matrix": matrix.tolist(),
              "overall": score_group(data), "train_median_answer_words": float(train_median),
              "groups": {name: score_group(data[mask]) for name, mask in groups.items()}}
    (args.output / "diagnostics.json").write_text(json.dumps(result, indent=2) + "\n")
    matrix_chart(matrix, args.output / "confusion.png")
    print(f"BGE concat | Official QEvasion test: {len(data)} unique aligned predictions")
    print(f"Macro-F1 {result['overall']['macro_f1']:.4f}   Accuracy {result['overall']['accuracy']:.4f}")
    print(pd.DataFrame(matrix, index=LABELS, columns=LABELS).to_string())
    for group, metrics in result["groups"].items():
        print(f"{group:<28} n={metrics['rows']:<3} Macro-F1={metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
