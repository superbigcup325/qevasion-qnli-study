"""按课程配置把原始字段转换为文本对。分组和标签仅供评估使用。"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def load_mapping(dataset):
    with (ROOT / "config" / f"{dataset}.json").open(encoding="utf-8") as stream:
        return json.load(stream)


def adapt_row(raw, mapping, split, index):
    """保留两侧顺序，并为标签错误指出具体样本。"""
    fields = mapping["fields"]
    record_id = raw[mapping["id_field"]] if "id_field" in mapping else index
    sample_id = f"{split}-{record_id}"
    pair = {}
    for key in ("text_a", "text_b"):
        value = raw[fields[key]]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{sample_id}: 空文本 {fields[key]}")
        pair[key] = value.strip()
    label = str(raw[fields["label"]]).strip()
    if label not in mapping["labels"]:
        raise ValueError(f"{sample_id}: 未收录的标签 {label!r}")
    return {
        "id": sample_id,
        **pair,
        "label": mapping["labels"][label],
        "group": {field: raw[field] for field in mapping["groups"]},
    }


def pair_text(sample):
    return f"{sample['text_a']} [SEP] {sample['text_b']}"
