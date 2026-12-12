"""用 BGE 原分词器测量逐侧截断样本数，并记录实际编码器权重的指纹。"""
import argparse
import hashlib
from pathlib import Path

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

from baseline import MODEL, MODEL_REV, ROOT, load_split


def audit(data_dir):
    weights = Path(hf_hub_download(MODEL, "model.safetensors", revision=MODEL_REV))
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV)
    limit = tokenizer.model_max_length
    print(f"{MODEL}@{MODEL_REV} | max_length={limit} | 包含特殊标记")
    for split in ("train", "test"):
        rows = load_split(data_dir, split)
        for key in ("text_a", "text_b"):
            lengths = tokenizer([row[key] for row in rows], truncation=False, padding=False,
                                return_length=True, verbose=False)["length"]
            count = sum(length > limit for length in lengths)
            print(f"{split:5s} {key}  超限={count}/{len(rows)}  最长={max(lengths)}")
    with weights.open("rb") as stream:
        print(f"model.safetensors  sha256={hashlib.file_digest(stream, 'sha256').hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "qevasion")
    audit(parser.parse_args().data_dir)
