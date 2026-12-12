"""在 QNLI 上用三种标注预算比较词袋模型和加问句覆盖率的模型。"""

import argparse
import csv
import gzip
import hashlib
import io
import json
import platform
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import pyarrow
import scipy
import sklearn
from sklearn.base import clone

ROOT = Path(__file__).resolve().parents[1]
LAB01 = ROOT.parent / "lab01-qa-evasion-detection"
sys.path.insert(0, str(LAB01 / "src"))

from adapter import load_mapping, pair_text
from tfidf import make_tfidf
from transfer import qnli_file, read_samples, settings, summarize_scores, with_coverage

SEEDS = (42, 43, 44)
MODELS = ("target_baseline", "adapted_coverage")
SCORES = ("accuracy", "macro_f1")


def subsets(train: list[dict]):
    """每个种子在两类内各打乱一次，按同一排列取前缀，训练时保留原行序。"""
    y = np.array([row["label"] for row in train])
    yes, no = (np.flatnonzero(y == label) for label in ("entailment", "not_entailment"))
    if len(yes) + len(no) != len(y) or min(len(yes), len(no)) == 0:
        raise ValueError("需要 QNLI 的两个类别")
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        a, b = rng.permutation(yes), rng.permutation(no)
        for percent in (10, 30):
            n = round(len(train) * percent / 100)
            k = round(n * len(yes) / len(train))
            yield percent, seed, np.sort(np.concatenate((a[:k], b[:n-k])))
    yield 100, None, np.arange(len(train))


def fit_pair(rows: list[dict], val: list[dict], run: dict, writer) -> None:
    """词表、IDF 只在这一批标注数据上拟合，两模型共用同一份特征。"""
    vec, head = (step for _, step in make_tfidf().steps)
    x = vec.fit_transform([pair_text(r) for r in rows])
    z = vec.transform([pair_text(r) for r in val])
    y = [r["label"] for r in rows]
    gold = [r["label"] for r in val]
    for model in MODELS:
        if model == "adapted_coverage":
            analyze = vec.build_analyzer()
            x = with_coverage(rows, x, analyze)
            z = with_coverage(val, z, analyze)
        clf = clone(head).fit(x, y)
        prob = clf.predict_proba(z)
        pred = clf.classes_[prob.argmax(axis=1)]
        run[model] = summarize_scores(gold, pred, clf.classes_)
        run[model]["settings"] = settings(clf)
        for row, label, p in zip(val, pred, prob.max(axis=1), strict=True):
            writer.writerow((run["percent"], run["seed"], row["id"], row["label"],
                             model, label, f"{p:.10f}"))
    run["gain"] = {s: run[MODELS[1]][s] - run[MODELS[0]][s] for s in SCORES}


def summary(runs: list[dict]) -> list[dict]:
    table = []
    for percent in (10, 30, 100):
        batch = [r for r in runs if r["percent"] == percent]
        item = {"percent": percent, "n": batch[0]["n"], "repeats": len(batch)}
        for model in (*MODELS, "gain"):
            item[model] = {}
            for score in SCORES:
                values = [r[model][score] for r in batch]
                item[model][score] = {"mean": mean(values),
                                      "sample_sd": stdev(values) if len(values) > 1 else None}
        table.append(item)
    return table


def run_experiment(data: Path, output: Path) -> None:
    mapping = load_mapping("qnli")
    train, val = (read_samples(qnli_file(mapping, split, data), "qnli", split)
                  for split in ("train", "validation"))
    info = {
        "dataset": mapping["dataset"], "subset": mapping["subset"], "revision": mapping["revision"],
        "sha256": mapping["splits"], "sampling_seeds": SEEDS, "classifier_seed": 42,
        "versions": {"python": platform.python_version(), "numpy": np.__version__,
                     "scipy": scipy.__version__, "scikit-learn": sklearn.__version__,
                     "pyarrow": pyarrow.__version__},
        "validation": dict(Counter(r["label"] for r in val)), "runs": [],
    }
    output.mkdir(parents=True, exist_ok=True)
    path = output / "predictions.csv.gz"
    with gzip.GzipFile(path, "wb", mtime=0) as gz, io.TextIOWrapper(gz, encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["percent", "seed", "id", "gold", "model", "prediction", "probability"])
        for percent, seed, ids in subsets(train):
            rows = [train[i] for i in ids]
            digest = hashlib.sha256("".join(r["id"] + "\n" for r in rows).encode()).hexdigest()
            run = {"percent": percent, "seed": seed, "n": len(rows), "train_ids_sha256": digest,
                   "labels": dict(Counter(r["label"] for r in rows))}
            fit_pair(rows, val, run, writer)
            info["runs"].append(run)
            print(percent, seed, len(rows), *(f"{run[m]['macro_f1']:.6f}" for m in (*MODELS, "gain")))
    info["summary"] = summary(info["runs"])
    (output / "metrics.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=LAB01 / "data/qnli")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    run_experiment(args.data, args.output)
