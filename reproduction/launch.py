"""Render the pinned upstream launchers for an eight-GPU Ray allocation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

MILES = Path(os.environ.get("MILES_DIR", Path(__file__).resolve().parents[1] / ".deps" / "miles")).resolve()
EXAMPLE = MILES / "examples/on_policy_distillation/qwen3_5_35b_selfdistill"
TEAM = "nvidia-nemo-framework"


def render(phase, root):
    teacher = phase == "teacher"
    env = dict(os.environ)
    profile = env.get("OPD_PROFILE", "gb")
    if profile not in {"gb", "h200", "b200"}:
        raise ValueError(f"Unknown OPD_PROFILE {profile!r}")
    nodes, gpus = ("2", "4") if profile == "gb" else ("1", "8")
    student_script = "phase2_opd_selfdistill.sh" if profile == "h200" else "phase2_gb200.sh"
    script = EXAMPLE / ("phase1_rlvr_teacher.sh" if teacher else student_script)
    for key in ("WANDB_API_KEY", "OPD_KL_COEF", "RAY_ADDRESS"):
        env.pop(key, None)
    env.update(MILES_DIR=str(MILES), EXAMPLE_DIR=str(EXAMPLE), MODEL_DIR=str(root / "models"),
               DATA_DIR=str(root / "data"), OUTPUT_DIR=str(root / phase),
               TEACHER_LOAD=str(root / "teacher-step5"), ACTOR_NUM_NODES=nodes, GPUS_PER_NODE=gpus,
               MODE=phase, UPSTREAM_SCRIPT=str(script))
    # Capture argv before actually submitting. Never give the xtrace-enabled scripts a key.
    with subprocess.Popen(["bash", "-c", r'''
        envsubst() { python3 -c 'import os,sys; print(os.path.expandvars(sys.stdin.read()),end="")'; }
        ray() { printf '%s\0' "$@" >&3; }
        exec 3>&1
        source "$UPSTREAM_SCRIPT" >/dev/null
    '''], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
        argv, err = child.communicate()
        if child.returncode:
            sys.stderr.buffer.write(err)
            raise RuntimeError(script)
    args = argv.decode().split("\0")[:-1]
    assert args[:2] == ["job", "submit"] and args.count("--no-wait") == 1
    args.remove("--no-wait")  # propagate the Ray driver's exit code to Slurm
    pos = next(i for i, a in enumerate(args) if a.startswith("--runtime-env-json="))
    runtime = json.loads(args[pos].split("=", 1)[1])
    variables = runtime["env_vars"]
    assert variables.pop("WANDB_API_KEY") == ""
    variables.update(PROMETHEUS_PORT="9090", WANDB_ENTITY=TEAM, WANDB_PROJECT="miles-opd")
    if profile == "gb":
        variables.update(NCCL_NVLS_ENABLE="0", NCCL_MNNVL_ENABLE="1")
    megatron = Path(env.get("MEGATRON_PATH", "/root/Megatron-LM"))
    variables["PYTHONPATH"] = f"{MILES}:{megatron}:{megatron.parent}/torchtitan"
    args[pos] = "--runtime-env-json=" + json.dumps(runtime)
    if teacher and profile != "h200":
        # Upstream only provides a Blackwell launcher for Phase 2.
        for flag, old, new in (
            ("--actor-num-nodes", "1", nodes),
            ("--actor-num-gpus-per-node", "8", gpus),
            ("--num-gpus-per-node", "8", gpus),
            ("--sglang-attention-backend", "fa3", "trtllm_mha"),
        ):
            assert args.count(flag) == 1 and args[args.index(flag) + 1] == old
            args[args.index(flag) + 1] = new
        args.extend(["--sglang-moe-runner-backend", "flashinfer_cutlass"])
    args.extend(["--wandb-team", TEAM])
    if trigger := env.get("OPD_SAVE_TRIGGER"):
        args.extend(["--save-trigger-sentinel", trigger])
    return args


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("phase", choices=["teacher", "pure", "grounded"])
    ap.add_argument("--root", type=Path, default=Path("/storage/miles-opd"))
    ap.add_argument("--print-only", action="store_true")
    opts = ap.parse_args()
    args = render(opts.phase, opts.root.resolve())
    print(json.dumps(args), flush=True)
    if not opts.print_only:
        os.chdir(MILES)
        os.execvp("ray", ["ray", *args])


if __name__ == "__main__":
    main()
