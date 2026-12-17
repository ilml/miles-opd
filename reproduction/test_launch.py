"""Small CPU checks for the external launcher. Run with python3 reproduction/test_launch.py."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from launch import render, TEAM
from pin_teacher import pin


class LaunchTest(unittest.TestCase):
    def test_recipes(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, OPD_PROFILE="gb", WANDB_API_KEY="private-test-string",
                                                            OPD_KL_COEF="0.9"):
            for phase in ("teacher", "pure", "grounded"):
                root = Path(tmp)
                argv = render(phase, root)
                self.assertNotIn("private-test-string", repr(argv))
                runtime = json.loads(next(x for x in argv if x.startswith("--runtime-env-json=")).split("=", 1)[1])
                self.assertNotIn("WANDB_API_KEY", runtime["env_vars"])
                self.assertEqual(runtime["env_vars"]["WANDB_ENTITY"], TEAM)
                is_teacher = phase == "teacher"
                expected = {
                    "num-rollout": 20 if is_teacher else 12,
                    "sglang-mem-fraction-static": 0.8 if is_teacher else 0.7,
                    "lr": "1e-5", "global-batch-size": 256, "rollout-batch-size": 32,
                    "n-samples-per-prompt": 8, "rollout-max-response-len": 24576, "eval-interval": 5,
                    "save-interval": 5, "actor-num-nodes": 2, "actor-num-gpus-per-node": 4, "num-gpus-per-node": 4,
                    "tensor-model-parallel-size": 2, "context-parallel-size": 2, "expert-model-parallel-size": 8,
                    "sglang-attention-backend": "trtllm_mha", "sglang-moe-runner-backend": "flashinfer_cutlass",
                    "wandb-project": "miles-opd", "wandb-team": TEAM,
                    "custom-rm-path": "examples.on_policy_distillation.qwen3_5_35b_selfdistill.rm.reward_func"
                    + ("_pure_opd" if phase == "pure" else ""),
                }
                self.assertEqual("--use-opd" in argv, not is_teacher)
                if not is_teacher:
                    expected.update({"opd-teacher-load": root / "teacher-step5", "opd-kl-coef": "0.2",
                                     "opd-type": "megatron"})
                for name, value in expected.items():
                    self.assertEqual(argv.count("--" + name), 1, name)
                    self.assertEqual(argv[argv.index("--" + name) + 1], str(value), name)
                config = (root / phase / "eval_dapo_heldout.yaml").read_text()
                self.assertIn(str(root / "data/dapo_eval.jsonl"), config)
                self.assertIn("opd_reward_mode: eval_math", config)

    def test_single_node_upstream_variants(self):
        with tempfile.TemporaryDirectory() as tmp:
            for profile in ("h200", "b200"):
                for phase in ("teacher", "pure", "grounded"):
                    with self.subTest(profile=profile, phase=phase), patch.dict(os.environ, OPD_PROFILE=profile):
                        args = render(phase, Path(tmp))
                        teacher = phase == "teacher"
                        hopper = profile == "h200"
                        expected = {
                            "actor-num-nodes": "1", "actor-num-gpus-per-node": "8", "num-gpus-per-node": "8",
                            "sglang-attention-backend": "fa3" if hopper else "trtllm_mha",
                            "moe-token-dispatcher-type": "alltoall" if teacher or hopper else "flex",
                            "sglang-mem-fraction-static": "0.8" if teacher or hopper else "0.7",
                            "num-rollout": "20" if teacher else "12",
                        }
                        for key, value in expected.items():
                            self.assertEqual(args[args.index("--" + key) + 1], value)
                        self.assertEqual("--sglang-moe-runner-backend" in args, not hopper)
                        self.assertEqual("--use-opd" in args, not teacher)
                        self.assertNotIn("NCCL_MNNVL_ENABLE", str(args))

    def test_external_save(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, OPD_SAVE_TRIGGER=""):
            root = Path(tmp)
            for phase in ("teacher", "pure", "grounded"):
                args = render(phase, root)
                trigger = str(root / "trigger")
                with patch.dict(os.environ, OPD_SAVE_TRIGGER=trigger):
                    requested = render(phase, root)
                self.assertEqual(requested, [*args, "--save-trigger-sentinel", trigger])
                self.assertEqual(requested[requested.index("--save-interval") + 1], "5")
                self.assertEqual(requested[requested.index("--eval-interval") + 1], "5")

    def test_teacher_pin(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            ckpt = root / "teacher" / "iter_0000004"
            ckpt.mkdir(parents=True)
            tracker = ckpt.parent / "latest_checkpointed_iteration.txt"
            tracker.write_text("4")
            with self.assertRaises(RuntimeError):
                pin(root)
            for path in (".metadata", "metadata.json", "__0_0.distcp"):
                (ckpt / path).touch()
            pin(root)
            tracker.write_text("19")
            pin(root)
            fixed = root / "teacher-step5"
            self.assertEqual((fixed / tracker.name).read_text(), "4")
            self.assertTrue((fixed / ckpt.name).samefile(ckpt))
            self.assertEqual(tracker.read_text(), "19")


if __name__ == "__main__":
    unittest.main()
