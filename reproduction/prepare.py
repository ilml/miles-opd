"""Download immutable inputs into a shared output directory and run upstream make_split."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request

MODEL = "Qwen/Qwen3.5-35B-A3B"
REV = "2508b2437e382c605eb0fc52b83f5545960f6b4a"
DATA = "datasets/zhuzilin/dapo-math-17k/resolve/2e65612930298bde4c5d58fd97b3f23a483aaff9"
MILES = Path(os.environ.get("MILES_DIR", Path(__file__).resolve().parents[1] / ".deps" / "miles")).resolve()
EXAMPLE = MILES / "examples/on_policy_distillation/qwen3_5_35b_selfdistill"


def fetch(url, dest, size, digest, lfs=True):
    def hasher():
        return hashlib.sha256() if lfs else hashlib.sha1(f"blob {size}\0".encode())

    if dest.exists():
        check = hasher()
        with dest.open("rb") as src:
            while chunk := src.read(8 << 20):
                check.update(chunk)
            if src.tell() != size or check.hexdigest() != digest:
                raise ValueError(f"Existing file does not match pinned input: {dest}")
        return
    for attempt in range(5):
        part = dest.with_suffix(dest.suffix + f".{os.getpid()}.{attempt}.partial")
        try:
            check = hasher()
            with urllib.request.urlopen(url, timeout=150) as src, part.open("xb") as out:
                while chunk := src.read(8 << 20):
                    check.update(chunk)
                    out.write(chunk)
                if out.tell() != size or check.hexdigest() != digest:
                    raise ValueError("size or hash mismatch")
            part.rename(dest)
            print(dest.name, size, check.hexdigest(), flush=True)
            return
        except Exception as exc:
            print("Retry", dest.name, type(exc).__name__, getattr(exc, "code", None), flush=True)
            if attempt == 4:
                raise
            time.sleep(5 * (attempt + 1))


def main(root):
    data, model = root / "data", root / "models" / MODEL.split("/")[-1]
    for d in data, model:
        d.mkdir(parents=True, exist_ok=True)
    src = data / "dapo-math-17k.jsonl"
    fetch(f"https://huggingface.co/{DATA}/{src.name}", src, 10490834,
          "cc9c39c2aa19177abe9464741e121cf4cac90fd25484ef3cdf86535101e3a5b6")
    subprocess.run([sys.executable, EXAMPLE / "make_split.py", "--src", src, "--out-dir", data], check=True)
    for split, digest in {
        "train": "b4e65ab3d9d0b6beb52065d46c215e51dc8eba7a9837729f28ec09288f868d2d",
        "eval": "7a09c5177893e36708564be113eac356c4bda135098756c31a8dc3a026536082",
    }.items():
        assert hashlib.sha256((data / f"dapo_{split}.jsonl").read_bytes()).hexdigest() == digest

    with urllib.request.urlopen(f"https://huggingface.co/api/models/{MODEL}/revision/{REV}?blobs=true", timeout=60) as fh:
        manifest = json.load(fh)
    assert manifest["sha"] == REV and len(manifest["siblings"]) == 27

    def download(row):
        name = row["rfilename"]
        assert Path(name).name == name
        fetch(f"https://huggingface.co/{MODEL}/resolve/{REV}/{name}", model / name, row["size"],
              row["lfs"]["sha256"] if "lfs" in row else row["blobId"], "lfs" in row)

    with concurrent.futures.ThreadPoolExecutor(6) as pool:
        list(pool.map(download, manifest["siblings"]))
    (root / "inputs.json").write_text(json.dumps({"model": MODEL, "sha": REV, "data": DATA,
                                                  "files": manifest["siblings"]}, indent=2))
    print("Inputs ready")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
