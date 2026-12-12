"""下载固定版本的官方两份 Parquet，并校验文件内容。"""
import argparse
import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
REVISION = "3afc18f0b582b3cfdb927822cff57ddc6e871f9c"
DIGESTS = {
    "train": "eca7855ada118a526cc0361d745b0a55534ca35b8b604d2f9cec4257c5f9fcb3",
    "test": "d1de67bd7b7ea68b7f49fcd1f468fd434bc2de3d84146c9217d36713c0546298",
}


def verify(path, split):
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != DIGESTS[split]:
        raise ValueError(f"{path}: SHA-256 {digest} 与固定版本不符")


def fetch(directory):
    directory.mkdir(parents=True, exist_ok=True)
    for split in DIGESTS:
        path = directory / f"{split}.parquet"
        if not path.exists():
            url = (f"https://huggingface.co/datasets/ailsntua/QEvasion/resolve/{REVISION}/"
                   f"data/{split}-00000-of-00001.parquet")
            with NamedTemporaryFile(dir=directory, delete=False) as temp:
                temp_path = Path(temp.name)
                try:
                    with urlopen(url, timeout=120) as response:
                        while block := response.read(1 << 20):
                            temp.write(block)
                    temp.flush()
                    verify(temp_path, split)
                    os.replace(temp_path, path)
                finally:
                    temp_path.unlink(missing_ok=True)
        verify(path, split)
        print(f"{path.name}  {DIGESTS[split]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "qevasion")
    fetch(parser.parse_args().data_dir)
