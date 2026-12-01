"""Download BANKING77 at a pinned Hugging Face revision and verify the files.

The dataset is CC BY 4.0 (PolyAI, Casanueva et al. 2020). The revision and the
SHA-256 of each file are fixed here, so a changed upstream file fails loudly
instead of silently changing the data.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

REPO = "PolyAI/banking77"
REVISION = "1846984189f2bc0ac51c6fc3a600fa9e1714e0c6"
RAW_DIR = Path("data/raw")
FILES = {
    "train.parquet": "data/train-00000-of-00001.parquet",
    "test.parquet": "data/test-00000-of-00001.parquet",
}
SHA256 = {
    "train.parquet": "8dc89b87a188509c42cce5a086e8f7c1ff4a225bdd9ae3f23e6cdfa5806e363a",
    "test.parquet": "1f40f777c33f0edfa6c530ff84fe2878db6490838c12d22d036f626948905341",
}


def url(remote: str) -> str:
    return f"https://huggingface.co/datasets/{REPO}/resolve/{REVISION}/{remote}"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch(raw_dir: Path = RAW_DIR) -> dict[str, str]:
    raw_dir.mkdir(parents=True, exist_ok=True)
    digests = {}
    for name, remote in FILES.items():
        path = raw_dir / name
        if not path.exists():
            urllib.request.urlretrieve(url(remote), path)
        digest = sha256(path)
        if digest != SHA256[name]:
            raise ValueError(f"{name}: SHA-256 {digest} does not match the pinned {SHA256[name]}")
        digests[name] = digest
    return digests


def main() -> None:
    for name, digest in fetch().items():
        sys.stdout.write(f"{name} {digest}\n")


if __name__ == "__main__":
    main()
