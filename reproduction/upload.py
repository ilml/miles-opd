"""Archive a published Miles save from a CPU job. Example:

    python3 reproduction/upload.py teacher 4 --log /work/slurm-123.out

The iteration is zero-based, as in iter_0000004. Run once per saved iteration.
Supply completed text logs with repeated --log. Use --dry-run for a local
inventory and redaction check, without importing wandb or hashing large shards.
"""

import argparse
import json
import netrc
import os
from pathlib import Path
import re
import stat
import tempfile


ENTITY = "nvidia-nemo-framework"
PROJECT = "miles-opd"
TRACKER = "latest_checkpointed_iteration.txt"
SAVES = {"teacher": (4, 9, 14, 19), "pure": (4, 9, 11), "grounded": (4, 9, 11)}
ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
SENSITIVE = re.compile(
    r"(?i)authorization\s*[:=]|\bbearer\s+|://[^/\s]+:[^/\s]+@|[?&](?:x-amz-|x-goog-|signature=|token=)"
    r"|(?:api[_-]?key|password|passwd|secret|access[_-]?key|private[_-]?key|session[_-]?token"
    r"|wandb[_-]?key|hf[_-]?token|github[_-]?token|cookie)[\"']?\s*(?:[:=]|\s)"
    r"|\b(?:wandb_v1_|github_pat_|gh[pousr]_|hf_[a-z\d]{20}|(?:AKIA|ASIA)[A-Z0-9]{16})"
    r"|\b[0-9a-f]{40}\b"
)


def file_size(path):
    info = path.lstat()
    if not stat.S_ISREG(info.st_mode) or not info.st_size:
        raise ValueError(f"Expected a nonempty regular file at {path}")
    return info.st_size


def checkpoint_files(folder, iteration, scratch):
    # A later completed save can advance the live tracker while we upload.
    # Reconstruct a tracker pointing at the single iteration in this artifact.
    published = (folder / TRACKER).read_text().strip()
    if iteration is None and published != "release":
        raise ValueError(f"Unpublished base in {folder}")
    if iteration is not None and int(published) < iteration:
        raise ValueError(f"Iteration {iteration} not yet published")
    tracker = scratch / TRACKER
    tracker.write_text("release" if iteration is None else str(iteration))
    files = {TRACKER: tracker}
    checkpoint = folder / ("release" if iteration is None else f"iter_{iteration:07d}")
    names = set(os.listdir(checkpoint))  # Only this one small, flat Megatron directory.
    # The pinned MCore torch_dist backend stores common state in the DCP
    # shard. Older versions write a separate common.pt, included when present.
    missing = {".metadata", "metadata.json"} - names
    if missing or not any(n.endswith(".distcp") for n in names):
        raise ValueError(f"Incomplete torch_dist save in {checkpoint}, missing {missing or 'shards'}")
    if json.loads((checkpoint / "metadata.json").read_text())["sharded_backend"] != "torch_dist":
        raise ValueError(f"Unexpected checkpoint backend in {checkpoint}")
    for name in sorted(names):
        if name not in {".metadata", "metadata.json", "common.pt", "integrity.json"} and not re.fullmatch(
            r"[\w.-]+\.distcp", name
        ):
            raise ValueError(f"Unexpected checkpoint entry {name!r}, inspect before uploading")
        files[f"{checkpoint.name}/{name}"] = checkpoint / name

    if iteration is None:
        return files
    # See miles/ray/rollout/rollout_executor.py and miles/utils/simple_checkpointer.py.
    for component in ("data_source", "executor", "generate_rollout", "eval_generate_rollout"):
        key = f"rollout/{iteration}/{component}/state.pt"
        if component in {"data_source", "executor"} or (folder / key).is_file():
            files[key] = folder / key
    prefix = f"rollout/{iteration}/debug_events"
    if (folder / prefix).is_dir():
        files.update(event_files(folder, prefix, scratch))
    files["eval_dapo_heldout.yaml"] = folder / "eval_dapo_heldout.yaml"
    return files


def private_values():
    secrets = {v for k, v in os.environ.items() if k.endswith(("_API_KEY", "_TOKEN", "_PASSWORD")) and v}
    try:
        secrets.update(row[2] for row in netrc.netrc().hosts.values() if row[2])
    except FileNotFoundError:
        pass
    return secrets


def event_files(folder, prefix, scratch):
    secrets = private_values()

    def clean(value):
        if isinstance(value, dict):
            result = {}
            for k, v in value.items():
                private = SENSITIVE.search(k + "=") or any(s in k for s in secrets)
                result[clean(k)] = "[redacted]" if private else clean(v)
            return result
        if isinstance(value, list):
            return [clean(v) for v in value]
        if isinstance(value, str):
            if (any(s in value for s in secrets) or SENSITIVE.search(value)
                    or "PRIVATE KEY" in value):
                return "[redacted]"
        return value

    # Only the specific flat event directory for this run or checkpoint.
    directory = folder / prefix
    files = {}
    for name in sorted(os.listdir(directory)):
        if not re.fullmatch(r"[\w.-]+\.jsonl", name):
            raise ValueError(f"Unexpected event filename {name!r}")
        source = directory / name
        file_size(source)
        dest = scratch / name
        with source.open() as src, dest.open("x") as dst:
            for line in src:
                try:
                    item = clean(json.loads(line))
                except json.JSONDecodeError:
                    if line.endswith("\n"):
                        raise
                    item = {"truncated": True}
                dst.write(json.dumps(item, ensure_ascii=False) + "\n")
        files[f"{prefix}/{name}"] = dest
    if not files:
        raise ValueError(f"Missing events in {directory}")
    return files


def sanitize_logs(logs, scratch):
    secrets = private_values()
    files = {}
    for index, log in enumerate(logs):
        file_size(log)
        name = f"log-{index:02d}.txt"
        dest = scratch / name
        redacted = 0
        with log.open(encoding="utf-8", errors="replace") as src, dest.open("x", encoding="utf-8") as dst:
            for raw in src:
                line = ANSI.sub("", raw)
                if "\x00" in line or "-----BEGIN " in line and "PRIVATE KEY" in line:
                    raise ValueError(f"Refusing binary or private-key material in log {index}")
                if any(key in line for key in secrets) or SENSITIVE.search(line):
                    redacted += 1
                    line = "[redacted]\n"
                dst.write(line)
        files[name] = dest
        print(f"{name}: {redacted} lines redacted", flush=True)
    return files


def publish(wandb, run, api, name, kind, files, metadata):
    artifact = wandb.Artifact(name, type=kind, metadata=metadata)
    for key, path in files.items():
        # Mutable policy stages a full local copy. Checkpoint shards here are
        # immutable once published and can exceed the free node-local space.
        artifact.add_file(str(path), name=key, policy="immutable", skip_cache=True)
    expected = {k: (e.size, e.digest) for k, e in artifact.manifest.entries.items()}
    if set(expected) != set(files):
        raise RuntimeError(f"Local manifest incomplete for {name}")
    saved = run.log_artifact(artifact).wait()
    ref = f"{ENTITY}/{PROJECT}/{name}:{saved.version}"
    remote = api.artifact(ref, type=kind)
    actual = {k: (e.size, e.digest) for k, e in remote.manifest.entries.items()}
    if remote.id != saved.id or actual != expected:
        raise RuntimeError(f"Remote manifest mismatch for {ref}")
    print(f"Verified {ref} ({len(actual)} files)", flush=True)
    return ref


def archive(opts, scratch):
    label = f"qwen35-{opts.phase}"
    metadata = {"phase": opts.phase}
    artifacts = []
    if opts.logs_only or opts.events_only:
        label += f"-{opts.train_run_id}"
    if opts.iteration is not None:
        label += f"-iter-{opts.iteration:07d}"
        metadata.update(iteration=opts.iteration, completed_updates=opts.iteration + 1)
    if opts.phase == "inputs":
        split = ["inputs.json", "data/dapo-math-17k.jsonl", "data/dapo_train.jsonl", "data/dapo_eval.jsonl"]
        artifacts.append(("qwen35-dapo-split", "dataset", {key: opts.root / key for key in split}))
        metadata["hf_revision"] = json.loads((opts.root / "inputs.json").read_text())["sha"]
        for part in ("train", "eval"):
            with (opts.root / "data" / f"dapo_{part}.jsonl").open() as f:
                metadata[f"{part}_count"] = sum(1 for line in f if line.strip())
        assert (metadata["train_count"], metadata["eval_count"]) == (16886, 512)
    if opts.log:
        artifacts.append((label + "-logs", "logs", sanitize_logs(opts.log, scratch)))
    if opts.events_only:
        folder = opts.root / opts.phase
        files = event_files(folder, "events", scratch)
        files["eval_dapo_heldout.yaml"] = folder / "eval_dapo_heldout.yaml"
        artifacts.append((label + "-events", "events", files))
    elif opts.phase != "inputs" and not opts.logs_only:
        folder = "models/Qwen3.5-35B-A3B_torch_dist" if opts.phase == "base" else opts.phase
        artifacts.append((label, "model", checkpoint_files(opts.root / folder, opts.iteration, scratch)))
    for name, kind, files in artifacts:
        sizes = {key: file_size(path) for key, path in files.items()}
        print(json.dumps({"artifact": name, "type": kind, "bytes": sum(sizes.values()), "files": sizes}), flush=True)
    if opts.dry_run:
        return

    for var in ("WANDB_DIR", "WANDB_CACHE_DIR", "WANDB_DATA_DIR", "WANDB_ARTIFACT_DIR", "WANDB_CONFIG_DIR"):
        os.environ[var] = str(scratch / var.lower())
        Path(os.environ[var]).mkdir()
    os.environ.update(WANDB_BASE_URL="https://api.wandb.ai", WANDB_MODE="online")
    for var in ("WANDB_RUN_ID", "WANDB_RESUME"):
        os.environ.pop(var, None)
    import wandb

    if opts.train_run_id:
        metadata["train_run_id"] = opts.train_run_id
    settings = wandb.Settings(disable_git=True, save_code=False, console="off")
    with wandb.init(entity=ENTITY, project=PROJECT, name=label, job_type="archive",
                    settings=settings, config=metadata) as run:
        api = wandb.Api(timeout=120)
        for name, kind, files in artifacts:
            ref = publish(wandb, run, api, name, kind, files, metadata)
            run.summary[kind] = ref


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["inputs", "base", *SAVES])
    parser.add_argument("iteration", type=int, nargs="?")
    parser.add_argument("--root", type=Path, default=Path("/storage/miles-opd"))
    parser.add_argument("--log", action="append", type=Path, default=[])
    parser.add_argument("--train-run-id")
    parser.add_argument("--logs-only", action="store_true", help="Archive a completed job log separately from its saves")
    parser.add_argument("--events-only", action="store_true", help="Archive completed per-rank events and eval YAML")
    parser.add_argument("--dry-run", action="store_true")
    opts = parser.parse_args()
    if opts.events_only:
        if opts.phase not in SAVES or opts.iteration is not None or opts.logs_only or not opts.train_run_id:
            parser.error("Use PHASE --events-only --train-run-id ID without an iteration")
    elif opts.logs_only:
        if opts.phase not in SAVES or opts.iteration is not None or not opts.log or not opts.train_run_id:
            parser.error("Use PHASE --logs-only --log PATH --train-run-id ID without an iteration")
    elif opts.phase in SAVES and (opts.iteration is None or not 0 <= opts.iteration <= max(SAVES[opts.phase])):
        parser.error("Choose an existing scheduled or recovery save by zero-based rollout ID")
    if opts.phase not in SAVES and opts.iteration is not None:
        parser.error("inputs and base have no iteration")
    os.umask(0o077)
    with tempfile.TemporaryDirectory(prefix="miles-archive-", dir="/tmp") as temp:
        archive(opts, Path(temp))


if __name__ == "__main__":
    main()
