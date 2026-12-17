"""Offline checks. These tests never submit work or need credentials."""
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import unittest

from history import selected
from prepare import fetch
from stage_image import image_info


class PortabilityTest(unittest.TestCase):
    def test_scheduling(self):
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            env = dict(os.environ, OPD_STORE=tmp, OPD_LOGS=tmp, OPD_SEGMENT="2",
                       OPD_GPU_PARTITION="gpu", OPD_CPU_PARTITION="cpu", OPD_TRAIN_TIME="04:00:00")
            for profile in ("gb", "h200", "b200"):
                env["OPD_PROFILE"] = profile
                plan = subprocess.run(["bash", "reproduction/submit.sh", "--dry-run", "train"],
                                      cwd=repo, env=env, check=True, text=True, capture_output=True)
                lines = plan.stderr.strip().splitlines()
                self.assertEqual(len(lines), 3)
                for line, phase in zip(lines, ("teacher", "pure", "grounded"), strict=True):
                    self.assertEqual(line.split()[-1], phase)
                    self.assertEqual("--dependency=afterok:123456" in line, phase != "teacher")
                    self.assertIn("--time=04:00:00", line)
                    self.assertEqual("--segment=2" in line, profile == "gb")
                    self.assertIn("--nodes=2 --gpus-per-node=4" if profile == "gb"
                                  else "--nodes=1 --gpus-per-node=8", line)
            env.update(OPD_CPU_CONSTRAINT="cpu_native", OPD_CONSTRAINT="gpu_native")
            for phase, constraint in (("stage", "cpu_native"), ("extract", "cpu_native"), ("convert", "gpu_native")):
                plan = subprocess.run(["bash", "reproduction/submit.sh", "--dry-run", phase],
                                      cwd=repo, env=env, check=True, text=True, capture_output=True)
                self.assertIn(f"--constraint={constraint}", plan.stderr)

    def test_service_lifetime(self):
        # Only the two local test doubles are on PATH. No cluster client can run.
        repo = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            folder = Path(tmp)
            commands = {
                "scontrol": 'printf "%s\\n" headnode workernode',
                "srun": """
case "${!#}" in
    worker) [[ "$*" == *"--nodelist=workernode"* ]] || exit 2 ;;
    head) [[ "$*" == *"--nodelist=headnode"* ]] || exit 2 ;;
    *) exit 2 ;;
esac
[[ "$*" == *"BRR_HEAD_NODE=headnode"* ]] || exit 3
if [[ ${!#} == "$FINISH_FIRST" ]]; then
    /bin/sleep 0.1
    exit "$TEST_STATUS"
fi
exec /bin/sleep 2
""",
            }
            for name, code in commands.items():
                path = folder / name
                path.write_text("#!/bin/bash\n" + code)
                path.chmod(0o700)
            env = dict(PATH=tmp, SLURM_JOB_ID="123", SLURM_JOB_NODELIST="test", OPD_STORE=tmp, OPD_LOGS=tmp,
                       OPD_REPO=str(repo), OPD_PROFILE="gb", OPD_RECOVERY="1", OPD_WALL_SECONDS="14400",
                       OPD_IMAGE=str(folder / "srun"))
            for role, status, expected in (("head", 0, 0), ("head", 42, 42), ("worker", 0, 65)):
                env.update(FINISH_FIRST=role, TEST_STATUS=str(status))
                result = subprocess.run(["/bin/bash", "reproduction/slurm_job.sh", "teacher"], env=env,
                                        cwd=repo, capture_output=True, timeout=5)
                self.assertEqual(result.returncode, expected, result.stderr)

    def test_platform(self):
        self.assertTrue(image_info("aarch64")[2].startswith("sha256:5bdf935691e4"))
        self.assertTrue(image_info("x86_64")[2].startswith("sha256:64754433b13e"))
        with self.assertRaises(SystemExit):
            image_info("unknown")

    def test_reused_inputs(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as tmp:
            path = Path(tmp) / "fixture"
            path.write_bytes(b"abc")
            digest = hashlib.sha256(b"abc").hexdigest()
            fetch("", path, 3, digest)
            fetch("", path, 3, hashlib.sha1(b"blob 3\0abc").hexdigest(), lfs=False)
            path.write_bytes(b"ABC")
            with self.assertRaises(ValueError):
                fetch("", path, 3, digest)

    def test_history(self):
        row = {"_step": 80, "rollout/step": 7, "rollout/raw_reward": 0, "train/step": 7, "train/loss": -0.0001,
               "eval/step": 4, "eval/dapo_heldout": 0.85, "unrelated": "omit"}
        self.assertEqual(list(selected(row)), [
            {"train/step": 7, "train/loss": -0.0001},
            {"rollout/step": 7, "rollout/raw_reward": 0},
            {"eval/step": 4, "eval/dapo_heldout": 0.85},
        ])


if __name__ == "__main__":
    unittest.main()
