"""统计官方原始划分，分别核对话题、同场访谈与相同文本的重叠。"""

import argparse
import json
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from datasets import load_dataset

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter

ROOT = Path(__file__).resolve().parents[1]
TEXT = ["question", "interview_answer"]
COLORS = ["#25667b", "#d88139"]


def normalized(series):
    return series.astype("string").str.strip().str.replace(r"\s+", " ", regex=True).str.casefold()


def text_keys(frame, fields):
    columns = [normalized(frame[field]) for field in fields]
    return [tuple(row) if all(pd.notna(x) and x for x in row) else None
            for row in zip(*columns)]


def audit(frame):
    lengths = {}
    for field in TEXT:
        words = frame[field].dropna().str.split().str.len()
        lengths[field] = {k: float(v) for k, v in words.describe(
            percentiles=[.25, .5, .75, .90, .95, .99]).items()}
    pair_keys = pd.Series(text_keys(frame, TEXT), index=frame.index)
    labels_per_pair = frame.groupby(pair_keys)["clarity_label"].nunique()
    schema = {}
    for field in frame:
        column = frame[field]
        nulls = int(column.isna().sum())
        blanks = sum(isinstance(x, str) and not x.strip() for x in column.dropna())
        schema[field] = {"dtype": str(column.dtype), "null": nulls, "blank": blanks,
                         "missing_fraction": (nulls + blanks) / len(frame)}
    return {
        "rows": len(frame), "fields": schema,
        "incomplete_inputs_or_gold": sum(k is None for k in text_keys(frame, [*TEXT, "clarity_label"])),
        "fully_duplicate_excess_rows": int(frame.duplicated().sum()),
        "duplicate_pair_excess_rows": int(pair_keys.dropna().duplicated().sum()),
        "pair_keys_with_conflicting_labels": int((labels_per_pair > 1).sum()),
        "clarity": frame["clarity_label"].value_counts().to_dict(),
        "evasion": frame["evasion_label"].replace(r"^\s*$", pd.NA, regex=True)
                    .fillna("(missing)").value_counts().to_dict(),
        "evasion_to_clarity": pd.crosstab(frame["evasion_label"], frame["clarity_label"]).to_dict(),
        "presidents": frame["president"].value_counts().to_dict(),
        "word_counts": lengths,
        "words_median_by_clarity": {
            field: frame[field].str.split().str.len().groupby(frame["clarity_label"]).median().to_dict()
            for field in TEXT
        },
    }


def overlap(train, test):
    checks = {"president": ["president"], "title": ["title"], "url": ["url"],
              "question": ["question"], "answer": ["interview_answer"], "pair": TEXT}
    result = {}
    for key, columns in checks.items():
        train_keys = {k for k in text_keys(train, columns) if k is not None}
        rows = [k for k in text_keys(test, columns) if k is not None]
        test_keys = set(rows)
        result[key] = {"train_unique": len(train_keys), "test_unique": len(test_keys),
                       "shared_unique": len(test_keys & train_keys),
                       "test_rows_seen": sum(k in train_keys for k in rows)}
    return result


def charts(frames, dest):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "figure.facecolor": "white", "axes.axisbelow": True})
    counts = pd.DataFrame({k: f["clarity_label"].value_counts() for k, f in frames.items()})
    counts = counts.sort_values("train", ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.8), layout="constrained",
                             gridspec_kw={"width_ratios": [1, 1.2]})
    ax = axes[0]
    pos = np.arange(len(counts))
    for j, split in enumerate(frames):
        bars = ax.barh(pos + (j - .5) * .34, counts[split] / counts[split].sum(), .31,
                       color=COLORS[j], label=f"{split.title()} (n={len(frames[split]):,})")
        ax.bar_label(bars, labels=[f"{n:,}" for n in counts[split]], padding=3, fontsize=8)
    ax.set_yticks(pos, counts.index)
    ax.invert_yaxis()
    ax.set_xlim(0, .88)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:.0%}"))
    ax.set_xlabel("Share within split")
    ax.set_title("Clarity label")
    ax.legend(loc="lower right", frameon=False, fontsize=8)
    ax.grid(axis="x", alpha=.18)
    strategies = frames["train"]["evasion_label"].value_counts()
    ax = axes[1]
    bars = ax.barh(strategies.index, strategies.values, color=COLORS[0])
    ax.invert_yaxis()
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_xlim(0, strategies.max() * 1.2)
    ax.set_xlabel("Training examples")
    ax.set_title("Evasion strategy")
    ax.grid(axis="x", alpha=.18)
    fig.savefig(dest / "clarity.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(8.6, 4.9), sharey=True, layout="constrained")
    labels = ["Ambivalent", "Clear Reply", "Clear Non-Reply"]
    for row, (split, frame) in enumerate(frames.items()):
        for ax, col, title in zip(axes[row], TEXT, ["Question", "Interview answer"]):
            for label, color in zip(labels, ["#246779", "#b75c24", "#79589e"]):
                selected = frame.loc[frame["clarity_label"] == label, col]
                words = np.sort(selected.dropna().str.split().str.len().to_numpy())
                ax.step(words, np.arange(1, len(words) + 1) / len(words), where="post",
                        color=color, label=label, linewidth=1.5)
            ax.set_xscale("log")
            ax.set_xlim((.9, 100) if col == "question" else (.9, 2500))
            ax.set_title(f"{split.title()} · {title}")
            if row == 1:
                ax.set_xlabel("Words (log scale)")
            ax.grid(alpha=.18)
        axes[row, 0].set_ylabel("Cumulative share")
    axes[0, 0].yaxis.set_major_formatter(FuncFormatter(lambda n, _: f"{n:.0%}"))
    axes[0, 1].legend(frameon=False, fontsize=8)
    fig.savefig(dest / "lengths.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=ROOT / "data/qevasion")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()
    # 从已校验的官方快照读取，复跑无需访问网络。
    files = {split: str(args.data / f"{split}.parquet") for split in ("train", "test")}
    dataset = load_dataset("parquet", data_files=files, cache_dir=str(args.data / "arrow_cache"))
    frames = {split: table.to_pandas() for split, table in dataset.items()}
    report = {split: audit(f) for split, f in frames.items()}
    report["overlap"] = overlap(frames["train"], frames["test"])
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "eda.json").write_text(json.dumps(report, indent=2, ensure_ascii=False,
                                                     allow_nan=False) + "\n", encoding="utf-8")
    charts(frames, args.output)


if __name__ == "__main__":
    main()
