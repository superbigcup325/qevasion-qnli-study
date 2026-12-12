"""在 GLUE QNLI 上比较冻结的 QEvasion 分类器、目标域基线和词项覆盖率特征。"""
import argparse
import csv
import hashlib
import json
import random
import platform
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlopen

import numpy as np
import pyarrow
import pyarrow.parquet as pq
import sklearn
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from adapter import ROOT, adapt_row, load_mapping, pair_text
from fetch_qevasion import DIGESTS, REVISION, verify
from tfidf import make_tfidf

SEED = 42


def qnli_file(mapping, split, data_dir):
    path = data_dir / f"{split}.parquet"
    expected = mapping["splits"][split]
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        base = f"https://huggingface.co/datasets/{mapping['dataset']}/resolve/{mapping['revision']}"
        url = f"{base}/{mapping['subset']}/{split}-00000-of-00001.parquet?download=true"
        with TemporaryDirectory(dir=path.parent) as tmp_dir:
            temp = Path(tmp_dir) / path.name
            with urlopen(url, timeout=120) as response, temp.open("wb") as stream:
                while chunk := response.read(1024 * 1024):
                    stream.write(chunk)
            if hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
                raise ValueError(f"{split}: 下载内容与发布方 SHA-256 不符")
            # 完整下载与校验后再原子替换，避免并发或中断留下损坏的缓存。
            temp.replace(path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"{path}: 文件 SHA-256 与固定版本不符")
    return path


def read_samples(path, dataset, split):
    mapping = load_mapping(dataset)
    if dataset == "qevasion":
        verify(path, split)
    table = pq.read_table(path)
    return [adapt_row(row, mapping, split, i) for i, row in enumerate(table.to_pylist())]


def summarize(samples):
    return {
        "rows": len(samples),
        # adapt_row 遇到缺失的必需字段立即报错，只有全量成功后才输出此统计。
        "missing_required": 0,
        "mean_question_words": np.mean([len(row["text_a"].split()) for row in samples]),
        "mean_candidate_words": np.mean([len(row["text_b"].split()) for row in samples]),
        "labels": dict(Counter(row["label"] for row in samples)),
    }


def summarize_scores(gold, pred, labels):
    return {
        "accuracy": accuracy_score(gold, pred),
        "macro_f1": f1_score(gold, pred, labels=labels, average="macro", zero_division=0),
        "labels": list(labels),
        "confusion_matrix": confusion_matrix(gold, pred, labels=labels).tolist(),
        "per_class": {label: stats for label, stats in
                      classification_report(gold, pred, labels=labels, output_dict=True,
                                            zero_division=0).items() if label in labels},
    }


def settings(lr):
    return {
        "feature_dim": int(lr.n_features_in_), "solver": lr.solver,
        "C": lr.C, "max_iter": lr.max_iter, "n_iter": int(lr.n_iter_[0]), "tol": lr.tol,
    }


def with_coverage(samples, matrix, analyze):
    # 分子是问句、候选句共有的词项数，分母是问句去重后的词项数。
    coverage = []
    for row in samples:
        asked = set(analyze(row["text_a"]))
        said = set(analyze(row["text_b"]))
        coverage.append(len(asked & said) / len(asked) if asked else 0.0)
    return hstack((matrix, csr_matrix(np.array(coverage)[:, None])), format="csr")


def run(qe_dir, qnli_dir, output):
    random.seed(SEED)
    np.random.seed(SEED)
    mapping = load_mapping("qnli")
    source = {s: read_samples(qe_dir / f"{s}.parquet", "qevasion", s) for s in ("train", "test")}
    target = {s: read_samples(qnli_file(mapping, s, qnli_dir), "qnli", s)
              for s in ("train", "validation")}
    metrics = {
        "dataset": mapping["dataset"], "subset": mapping["subset"], "revision": mapping["revision"],
        "sha256": mapping["splits"], "seed": SEED,
        "source_revision": REVISION, "source_sha256": DIGESTS,
        "versions": {"python": platform.python_version(), "numpy": np.__version__, "scikit-learn": sklearn.__version__,
                     "pyarrow": pyarrow.__version__},
        "data_summary": {s: summarize(rows) for s, rows in target.items()},
        "source_projection": mapping["source_projection"],
    }
    # 源场景基线只接触 QEvasion 训练标签。
    timings = {}
    start = perf_counter()
    source_clf = make_tfidf(ngram_max=1, class_weight=None)
    source_clf.fit([pair_text(row) for row in source["train"]], [row["label"] for row in source["train"]])
    source_pred = source_clf.predict([pair_text(row) for row in source["test"]])
    timings["source_fit_and_test"] = perf_counter() - start
    metrics["source_qevasion_test"] = summarize_scores(
        [row["label"] for row in source["test"]], source_pred, source_clf.classes_)

    train, val = target["train"], target["validation"]
    y_train = [r["label"] for r in train]
    y_val = [r["label"] for r in val]
    labels = sorted(mapping["labels"].values())
    train_texts, val_texts = [pair_text(r) for r in train], [pair_text(r) for r in val]
    # 按事前给定的语义近似映射，将源模型的后验概率按目标标签相加。
    start = perf_counter()
    source_proba = source_clf.predict_proba(val_texts)
    direct = np.zeros((len(val), len(labels)))
    for i, name in enumerate(source_clf.classes_):
        target_label = mapping["source_projection"][name]
        direct[:, labels.index(target_label)] += source_proba[:, i]

    timings["frozen_validation_inference"] = perf_counter() - start

    # 在目标训练集上拟合词表、IDF 和分类头，复用与源模型一致的配置。
    start = perf_counter()
    target_clf = make_tfidf(ngram_max=1, class_weight=None)
    target_clf.fit(train_texts, y_train)
    assert list(target_clf.classes_) == labels
    plain = target_clf.predict_proba(val_texts)
    timings["target_fit_and_validation"] = perf_counter() - start
    start = perf_counter()
    vec, lr = (estimator for _, estimator in target_clf.steps)
    analyze = vec.build_analyzer()
    x_train = with_coverage(train, vec.transform(train_texts), analyze)
    x_val = with_coverage(val, vec.transform(val_texts), analyze)
    adapted_clf = clone(lr).fit(x_train, y_train)
    adapted = adapted_clf.predict_proba(x_val)
    # 计入覆盖率特征构造、重新拟合分类器和验证集预测，复用上一阶段已拟合的 IDF。
    timings["adapted_transform_fit_and_validation_reusing_idf"] = perf_counter() - start
    metrics["settings"] = {
        "source_baseline": settings(source_clf[-1]), "target_baseline": settings(lr),
        "adapted_coverage": settings(adapted_clf),
    }

    models = {"frozen_source": direct, "target_baseline": plain, "adapted_coverage": adapted}
    metrics["qnli_validation"] = {}
    predictions = {}
    for key, probabilities in models.items():
        predicted = np.array(labels)[probabilities.argmax(axis=1)]
        predictions[key] = predicted
        metrics["qnli_validation"][key] = summarize_scores(y_val, predicted, labels)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "predictions.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["id", "gold", "model", "prediction", "probability", *[f"p_{x}" for x in labels]])
        for i, row in enumerate(val):
            for key, probabilities in models.items():
                writer.writerow([row["id"], row["label"], key, predictions[key][i],
                                 f"{probabilities[i].max():.10f}", *[f"{p:.10f}" for p in probabilities[i]]])
    (output / "timings.json").write_text(json.dumps(timings, indent=2) + "\n", encoding="utf-8")
    (output / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n",
                                         encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qevasion-dir", type=Path, default=ROOT / "data/qevasion")
    parser.add_argument("--qnli-dir", type=Path, default=ROOT / "data/qnli")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/transfer")
    args = parser.parse_args()
    run(args.qevasion_dir, args.qnli_dir, args.output)
