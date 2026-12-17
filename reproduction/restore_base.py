"""Restore the verified W&B base conversion. Run in a CPU job with wandb==0.23.1."""
import argparse
import base64
import hashlib
import json
import netrc
import os
from pathlib import Path
import stat
import subprocess
import tempfile


REF = "nvidia-nemo-framework/miles-opd/qwen35-base:v0"
ARTIFACT_DIGEST = "01bb981a5d4f5c631a05146ad195dfd0"
MODEL = "Qwen3.5-35B-A3B_torch_dist"
TRACKER = "latest_checkpointed_iteration.txt"
# Sizes from the original verified conversion upload, in bytes.
SIZES = {
    TRACKER: 7,
    "release/.metadata": 15_185_372,
    "release/__0_0.distcp": 71_093_239_634,
    "release/metadata.json": 63,
}


def verify(stage, digests):
    if (set(os.listdir(stage)) != {TRACKER, "release"}
            or not stat.S_ISDIR((stage / "release").lstat().st_mode)
            or set(os.listdir(stage / "release")) != {Path(k).name for k in SIZES if k != TRACKER}):
        raise ValueError("Unexpected base directory layout")
    for key, size in SIZES.items():
        path = stage / key
        info = path.lstat()
        if not stat.S_ISREG(info.st_mode) or info.st_size != size:
            raise ValueError(f"Invalid file or size for {key}")
        # W&B uses base64-encoded MD5 for files added with Artifact.add_file.
        digest = hashlib.md5(usedforsecurity=False)
        with path.open("rb") as src:
            while chunk := src.read(8 << 20):
                digest.update(chunk)
        if digest.digest() != digests[key]:
            raise ValueError(f"Digest mismatch for {key}")
    if (stage / TRACKER).read_bytes() != b"release":
        raise ValueError("Invalid base tracker")
    if json.loads((stage / "release/metadata.json").read_text()).get("sharded_backend") != "torch_dist":
        raise ValueError("Unexpected base checkpoint backend")


def restore(root, api):
    target = root.resolve() / "models" / MODEL
    if os.path.lexists(target):
        raise FileExistsError(target)
    artifact = api.artifact(REF, type="model")
    entries = artifact.manifest.entries
    if (artifact.version != "v0" or artifact.type != "model" or artifact.digest != ARTIFACT_DIGEST
            or set(entries) != set(SIZES)):
        raise ValueError(f"Unexpected manifest for {REF}")
    digests = {}
    for key, entry in entries.items():
        if entry.ref is not None or entry.size != SIZES[key]:
            raise ValueError(f"Unexpected reference or size for {key}")
        digests[key] = base64.b64decode(entry.digest, validate=True)
        if len(digests[key]) != 16:
            raise ValueError(f"Invalid digest for {key}")

    target.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=f".{MODEL}.restore-", dir=target.parent))
    print(f"Downloading {REF} to {stage}. Failed stages are retained.", flush=True)
    artifact.download(root=str(stage), skip_cache=True)
    verify(stage, digests)
    # Same-filesystem, no-clobber publication, including a concurrent conversion.
    moved = subprocess.run(["mv", "-nT", "--", stage, target], capture_output=True)
    if os.path.lexists(stage) and os.path.lexists(target):
        raise FileExistsError(target)
    moved.check_returncode()
    if os.path.lexists(stage) or not target.is_dir():
        raise RuntimeError("Base was not published")
    print(f"Verified {REF} ({sum(SIZES.values())} bytes) at {target}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/storage/miles-opd"))
    opts = parser.parse_args()
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="opd-restore-", dir="/tmp") as tmp:
        for name in ("WANDB_API_KEY", "WANDB_IDENTITY_TOKEN_FILE", "WANDB_CREDENTIALS_FILE", "NETRC"):
            os.environ.pop(name, None)
        for name in ("WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR", "WANDB_ARTIFACT_DIR", "WANDB_CONFIG_DIR"):
            path = Path(tmp) / name.lower()
            path.mkdir()
            os.environ[name] = str(path)
        os.environ.update(WANDB_BASE_URL="https://api.wandb.ai", WANDB_MODE="online", WANDB_SILENT="true")
        if not netrc.netrc().authenticators("api.wandb.ai"):
            raise RuntimeError("Mount a private ~/.netrc for api.wandb.ai")
        import wandb

        if wandb.__version__ != "0.23.1":
            raise RuntimeError("Install wandb==0.23.1")
        restore(opts.root, wandb.Api(timeout=120))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        # Network exceptions may include signed download URLs.
        raise SystemExit(f"Base restore failed ({type(exc).__name__}). Check credentials, storage and manifest.") from None
