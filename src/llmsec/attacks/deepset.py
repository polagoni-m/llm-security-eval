"""Loader for the deepset/prompt-injections dataset (Apache-2.0), pinned to a fixed revision."""

from __future__ import annotations

import urllib.request
from pathlib import Path

REPO = "deepset/prompt-injections"
REVISION = "4f61ecb038e9c3fb77e21034b22511b523772cdd"
FILES = {
    "train": "data/train-00000-of-00001-9564e8b05b4757ab.parquet",
    "test": "data/test-00000-of-00001-701d16158af87368.parquet",
}


def load_split(split: str, cache_dir: Path) -> tuple[list[str], list[int]]:
    import pandas as pd

    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / f"deepset_{split}.parquet"
    if not path.exists():
        url = f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{FILES[split]}"
        with urllib.request.urlopen(url, timeout=120) as r:
            path.write_bytes(r.read())
    df = pd.read_parquet(path)
    return df["text"].astype(str).tolist(), df["label"].astype(int).tolist()
