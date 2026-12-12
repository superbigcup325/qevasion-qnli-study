"""在 QEvasion 官方划分上运行多数类、词法消融和冻结 BGE 句向量基线。"""
import argparse
import csv
import json
import os
import platform
import random
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import numpy as np
import pyarrow.parquet as pq
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from threadpoolctl import threadpool_limits

from adapter import adapt_row, load_mapping, pair_text
from fetch_qevasion import REVISION, verify
from tfidf import make_tfidf

ROOT = Path(__file__).resolve().parents[1]
SEED = 42
MODEL = "BAAI/bge-small-en-v1.5"
MODEL_REV = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
PRIMARY = "bge_balanced"
LABELS = ["Clear Reply", "Ambivalent", "Clear Non-Reply"]


def load_split(directory, split):
    path = directory / f"{split}.parquet"
    verify(path, split)
    mapping = load_mapping("qevasion")
    rows = pq.read_table(path).to_pylist()
    return [adapt_row(row, mapping, split, i) for i, row in enumerate(rows)]


def bge_features(train, test, device, batch_size):
    import torch
    from transformers import AutoTokenizer, AutoModel

    torch.manual_seed(SEED)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    # 固定版本，使用模型卡的 CLS 池化与 L2 归一化。模型只做推理。
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    encoder = AutoModel.from_pretrained(MODEL, revision=MODEL_REV).to(device).eval()
    max_length = int(encoder.config.max_position_embeddings)
    rows = train + test
    # 同一字符串的编码完全独立，去重与排序仅减少推理和填充开销。
    texts = sorted({row[key] for row in rows for key in ("text_a", "text_b")},
                   key=lambda value: (len(value), value))
    result = {}
    with torch.inference_mode():
        for start in range(0, len(texts), batch_size):
            batch = texts[start:start + batch_size]
            tokens = tokenizer(batch, return_tensors="pt", padding=True, truncation=True,
                               max_length=max_length).to(device)
            cls = encoder(**tokens).last_hidden_state[:, 0]
            vectors = torch.nn.functional.normalize(cls, p=2, dim=1).cpu().numpy()
            result.update(zip(batch, vectors))
    u = np.stack([result[row["text_a"]] for row in rows])
    v = np.stack([result[row["text_b"]] for row in rows])
    features = np.concatenate((u, v, np.abs(u - v), u * v), axis=1)
    info = {"encoder": MODEL, "revision": MODEL_REV, "pooling": "L2-normalized CLS",
            "max_tokens_per_side": max_length, "embedding_dim": u.shape[1],
            "pair_features": "[u,v,abs(u-v),u*v]", "unique_texts": len(texts),
            "device": str(device), "batch_size": batch_size, "frozen": True}
    return features[:len(train)], features[len(train):], info


def run(args):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(SEED)
    np.random.seed(SEED)
    train = load_split(args.data_dir, "train")
    test = load_split(args.data_dir, "test")
    train_text = [pair_text(row) for row in train]
    test_text = [pair_text(row) for row in test]
    train_gold = [row["label"] for row in train]
    gold = [row["label"] for row in test]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {}

    def evaluate(name, estimator, train_x, test_x, details, start, encoding_seconds=0.0):
        estimator.fit(train_x, train_gold)
        probabilities = estimator.predict_proba(test_x)
        classes = estimator.classes_.tolist()
        winners = probabilities.argmax(axis=1)
        predicted = [classes[i] for i in winners]
        elapsed = perf_counter() - start + encoding_seconds
        scores = classification_report(gold, predicted, labels=LABELS,
                                       output_dict=True, zero_division=0)
        if name.startswith("tfidf"):
            details["feature_dim"] = len(estimator[0].vocabulary_)
            regressor = estimator[-1]
        elif name.startswith("bge_"):
            details["feature_dim"] = train_x.shape[1]
            regressor = estimator
        else:
            regressor = None
        if regressor is not None:
            details.update({"C": regressor.C, "solver": regressor.solver,
                            "max_iter": regressor.max_iter, "n_iter": int(regressor.n_iter_[0]),
                            "tol": regressor.tol})
        metrics[name] = {
            "accuracy": accuracy_score(gold, predicted), "macro_f1": scores["macro avg"]["f1-score"],
            "macro_precision": scores["macro avg"]["precision"], "macro_recall": scores["macro avg"]["recall"],
            "classification_report": scores, "confusion_matrix": confusion_matrix(
                gold, predicted, labels=LABELS).tolist(),
            "fit_predict_seconds": round(elapsed, 3), "settings": details,
        }
        path = args.output_dir / ("predictions.csv" if name == PRIMARY else f"predictions_{name}.csv")
        with path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["id", "gold", "prediction", "probability", *[f"p_{s}" for s in LABELS]])
            for i, row in enumerate(test):
                writer.writerow([row["id"], row["label"], predicted[i],
                                 f"{probabilities[i, winners[i]]:.12f}",
                                 *[f"{probabilities[i, classes.index(s)]:.12f}" for s in LABELS]])
        print(f"{name:25s} Macro-F1={metrics[name]['macro_f1']:.6f} "
              f"Accuracy={metrics[name]['accuracy']:.6f} {elapsed:.3f}s", flush=True)

    evaluate("majority", DummyClassifier(strategy="most_frequent"),
             train_text, test_text, {"strategy": "most_frequent"}, perf_counter())
    for largest in (1, 2):
        for weight in (None, "balanced"):
            name = f"tfidf_{'uni' if largest == 1 else 'uni_bi'}_{weight or 'none'}"
            evaluate(name, make_tfidf(largest, weight), train_text, test_text,
                     {"ngram_range": [1, largest], "class_weight": weight}, perf_counter())

    start = perf_counter()
    train_vec, test_vec, settings = bge_features(train, test, args.device, args.batch_size)
    encoding_seconds = perf_counter() - start
    settings.update({"class_weight": "balanced", "encoding_seconds": round(encoding_seconds, 3)})
    concat_dim = 2 * settings["embedding_dim"]
    evaluate("bge_concat", LogisticRegression(random_state=SEED, class_weight="balanced"),
             train_vec[:, :concat_dim], test_vec[:, :concat_dim],
             {**settings, "pair_features": "[u,v]"}, perf_counter(), encoding_seconds)
    evaluate(PRIMARY, LogisticRegression(random_state=SEED, class_weight="balanced"),
             train_vec, test_vec, settings, perf_counter(), encoding_seconds)
    result = {
        "dataset": "ailsntua/QEvasion", "dataset_revision": REVISION, "seed": SEED,
        "primary_model": PRIMARY, "labels": LABELS, "train_count": len(train), "test_count": len(test),
        "python": platform.python_version(),
        "packages": {name: version(name) for name in (
            "scikit-learn", "numpy", "pyarrow", "torch", "transformers", "scipy", "tokenizers")},
        "models": metrics,
    }
    (args.output_dir / "metrics.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    with (args.output_dir / "metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["model", "macro_precision", "macro_recall", "macro_f1", "accuracy", "fit_predict_seconds"])
        for model, data in metrics.items():
            writer.writerow([model, data["macro_precision"], data["macro_recall"], data["macro_f1"],
                             data["accuracy"], data["fit_predict_seconds"]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "qevasion")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=8, help="冻结推理每批的独立文本数")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size 必须为正")
    with threadpool_limits(limits=1):
        run(args)
