"""Materialize the native pinned Docker Hub OCI manifest in a fresh node-local workspace."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import time
from urllib.request import Request, urlopen

# Per-platform manifests for radixark/miles:dev-202612160139.
MANIFESTS = {
    "arm64": ("aarch64-linux-gnu", "sha256:5bdf935691e4c9d9b663d57af92360260070574ff65db4a9964aa58422007642"),
    "amd64": ("x86_64-linux-gnu", "sha256:64754433b13e6fbdb0088c6e59109ca64e2015117860fdb89c36b326d964e361"),
}
BASE = "https://registry-1.docker.io/v2/radixark/miles/"
MEDIA = "application/vnd.oci.image.manifest.v1+json"
BLOBS = Path("oci/blobs/sha256")


def image_info(machine):
    machine = machine.lower()
    arch = {"aarch64": "arm64", "x86_64": "amd64"}.get(machine, machine)
    if arch not in MANIFESTS:
        raise SystemExit(f"No pinned Miles image for {machine}")
    multiarch, digest = MANIFESTS[arch]
    return arch, multiarch, digest


def fetch(digest, manifest=False):
    path = BLOBS / digest.split(":")[1]
    for attempt in range(6):
        try:
            with urlopen("https://auth.docker.io/token?service=registry.docker.io&scope=repository:radixark/miles:pull",
                         timeout=60) as response:
                token = json.load(response)["token"]
            request = Request(BASE + ("manifests/" if manifest else "blobs/") + digest,
                              headers={"Accept": MEDIA} if manifest else {})
            request.add_unredirected_header("Authorization", "Bearer " + token)
            check = hashlib.sha256()
            with urlopen(request, timeout=180) as src, path.open("wb") as out:
                while chunk := src.read(8 << 20):
                    check.update(chunk)
                    out.write(chunk)
            if digest != "sha256:" + check.hexdigest():
                raise ValueError("OCI digest mismatch")
            if path.stat().st_size > 128 << 20:
                print(digest, path.stat().st_size)
            return path
        except Exception as exc:
            print(digest, type(exc).__name__, getattr(exc, "code", None))
            if attempt == 5:
                raise
            time.sleep(5 * (attempt + 1))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-info", action="store_true", help="Print native architecture, library triplet and digest")
    args = parser.parse_args()
    arch, multiarch, image_digest = image_info(platform.machine())
    if args.image_info:
        print(arch, multiarch, image_digest)
        return
    BLOBS.mkdir(parents=True)
    path = fetch(image_digest, True)
    manifest = json.loads(path.read_text())
    assert manifest["mediaType"] == MEDIA
    config = json.loads(fetch(manifest["config"]["digest"]).read_text())
    assert config["architecture"] == arch
    cfg = config["config"]
    assert cfg["Entrypoint"] == ["/opt/nvidia/nvidia_entrypoint.sh"] and not cfg.get("Volumes")
    assert cfg["WorkingDir"] == "/root/" and not cfg.get("Cmd")
    assert cfg["Labels"]["miles.image-inputs"] == "6290afc4a58c58d3d2bd5f19306fa0a6083a4ba0ba4715d46568a9bfd2c45783"
    layers = {layer["digest"]: layer["size"] for layer in manifest["layers"]}
    print(len(layers), "distinct layers", sum(layers.values()), "compressed bytes")
    with ThreadPoolExecutor(5) as pool:
        for digest, output in zip(layers, pool.map(fetch, layers), strict=True):
            assert output.stat().st_size == layers[digest]
    Path("oci/oci-layout").write_text(json.dumps({"imageLayoutVersion": "1.0.0"}))
    ref = {"mediaType": MEDIA, "digest": image_digest, "size": path.stat().st_size,
           "annotations": {"org.opencontainers.image.ref.name": "miles"}}
    Path("oci/index.json").write_text(json.dumps({"schemaVersion": 2, "manifests": [ref]}))
    print("Verified all OCI blobs. Unpacking locally.")
    subprocess.run(["umoci", "raw", "unpack", "--rootless", "--image", "oci:miles", "rootfs"], check=True)
    # Equivalent to Enroot docker::configure for this image's fixed working dir and entrypoint.
    etc = Path("rootfs/etc")
    (etc / "environment").write_text("".join(f"{entry}\n" for entry in cfg["Env"]))
    (etc / "fstab").write_text("")
    (etc / "rc.local").write_text("")
    (etc / "rc").write_text(f"""# enroot-provenance: docker://registry-1.docker.io#radixark/miles@{image_digest}
cd /root && unset OLDPWD || exit 1
if [ -s /etc/rc.local ]; then . /etc/rc.local; fi
exec /opt/nvidia/nvidia_entrypoint.sh "$@"
""")
    for file in ("root/Megatron-LM/megatron", "opt/nvidia/nvidia_entrypoint.sh", "opt/sglang/bin/ray"):
        assert (Path("rootfs") / file).exists(), file


if __name__ == "__main__":
    main()
