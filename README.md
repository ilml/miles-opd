# Qwen3.5-35B-A3B self-distillation on GB300

The [upstream example](https://github.com/radixark/miles/tree/7780d4afbb6b50a4ec465a0b027cbc5efb826753/examples/on_policy_distillation/qwen3_5_35b_selfdistill)
is pinned at [7780d4af](https://github.com/radixark/miles/commit/7780d4afbb6b50a4ec465a0b027cbc5efb826753).
This repository contains only the reproduction scripts and documentation.
Miles is an external dependency. Its shell scripts, example reward functions,
conversion utility and training driver are loaded from a separate checkout.

## Setup

Run this once on the shared code filesystem before submitting jobs.

```bash
bash reproduction/bootstrap.sh
python3 -B reproduction/test_launch.py
```

The bootstrap script fetches the pinned commit into the ignored `.deps/miles`
directory. To reuse an existing checkout, set `MILES_DIR` to its absolute path
before bootstrap and expose it to every job. Bootstrap checks the commit and
tracked files. The tests verify the launch arguments and teacher checkpoint
selection on CPU. Scripts use the Miles image for Python dependencies.
The separate source checkout takes precedence on PYTHONPATH.

## Environment

* Mount the checkout at `/opd/miles-opd` and a shared project storage directory at
  `/storage`. The experiment directory is `/storage/miles-opd`. Use an empty
  directory for a new experiment. Keep Slurm logs in a private job directory
  outside the checkout on the home filesystem.
* Use the ARM64 image `radixark/miles:dev-202612160139` (manifest
  `sha256:5bdf935691e4c9d9b663d57af92360260070574ff65db4a9964aa58422007642`).
  Where no shared image exists, run `bash reproduction/stage_image.sh`
  once in a `python:3.12-slim` ARM64 CPU job. This checks each OCI layer digest,
  unpacks the pinned root filesystem under node-local /tmp and publishes
  `/storage/miles-opd/miles-5bdf935691e4.sqsh` with the image's Enroot entrypoint.
  Use the host path to that image when submitting subsequent jobs.
  When Pyxis mounts the user's home over /root, also run
  `bash reproduction/extract_runtime.sh` once in the slim CPU image.
  Each Miles container will unpack the original Megatron-LM
  (`e82afba6b7ea5a4e4c0845ff1ba5d6566bfc7b37`) and torchtitan code from
  this image under node-local /tmp.
  Give each training job two nodes on one NVLink domain, four GPUs per node,
  with one Slurm task per node. Set `BRR_HEAD_NODE` to the first hostname.
* W&B uses the account in the user's private `~/.netrc` for `api.wandb.ai`
  and writes to [nvidia-nemo-framework/miles-opd](https://forge.coreweave.com/wandb/nvidia-nemo-framework/miles-opd).
  The upstream shell scripts enable xtrace. The launcher removes WANDB_API_KEY
  from their environment and from the Ray runtime JSON.

## Execution order

Run these commands from the repository root in Slurm allocations.

1. In a CPU job, run `python3 reproduction/prepare.py /storage/miles-opd`.
   This downloads pinned HF revisions of Qwen/Qwen3.5-35B-A3B and
   zhuzilin/dapo-math-17k and calls upstream make_split.py with its defaults.
   The expected split is 16,886 train and 512 held-out examples, seed 42,
   eval MD5 `4e3256d828144d5dbaf5ece52041ff4f`.
2. On a GPU node, run `bash reproduction/convert.sh` with a single process
   for the upstream HF to torch_dist conversion. Check the release tracker
   before submitting training.
3. Start `bash reproduction/run.sh teacher worker` on the second node and
   `bash reproduction/run.sh teacher head` on the first in concurrent Slurm
   steps. The worker is a service that Slurm should stop after the head
   finishes. The head waits for the actual Ray result. The teacher runs all
   20 rollouts. For the H200-only teacher script the launcher maps 1×8 to
   2×4 and uses trtllm_mha and flashinfer_cutlass from the upstream Blackwell
   example. It keeps the teacher's 0.8 memory fraction and alltoall dispatcher.
   Use the `batch` partition with a four-hour limit. The head requests one
   supplementary save through Miles' `--save-trigger-sentinel` when about
   75 minutes remain. It is consumed at the next completed update. Both
   regular save and evaluation intervals remain 5. On timeout, verify the
   published tracker and resubmit the same phase and output path. The
   upstream scripts already set `--load` to that path. Associate each
   pending student job with the new teacher job ID if a retry is needed.
4. As soon as Slurm returns the teacher job ID, submit two separate jobs
   as in step 3 with `pure` and `grounded` in place of `teacher`. Set
   `--dependency=afterok:<teacher-job-id>` on both. They remain pending
   until the teacher succeeds and can then overlap (16 GPUs total).
5. On successful completion of all 20 rollouts the teacher head runs
   `reproduction/pin_teacher.py` to publish a separate parent directory
   pointing to `teacher/iter_0000004`, with its own tracker. Miles saves
   by zero-based rollout ID. Both student jobs verify the final teacher
   tracker (19) and the fixed fifth-update tracker (4) before launching.
   Both use upstream phase2_gb200.sh with 12 rollouts,
   the original base student and the same fixed fifth-update teacher.
6. Archive the data and conversion with `python3 reproduction/upload.py inputs`
   and `python3 reproduction/upload.py base` respectively in CPU jobs.
   For each published save, run `python3 reproduction/upload.py teacher 4`
   in a CPU job, replacing the phase and iteration. The teacher saves at
   4, 9, 14, 19 and the students at 4, 9, 11. Also archive recovery saves
   by their actual zero-based iteration. Add `--train-run-id ID`
   for provenance and repeated `--log /path/to/completed.log` for text
   logs. The uploader checks each W&B artifact manifest after upload.
   To archive a job log independently of any checkpoint, use
   `python3 reproduction/upload.py teacher --logs-only --log /path/to/job.out --train-run-id ID`.
   To archive the final event files and eval configuration, use
   `python3 reproduction/upload.py teacher --events-only --train-run-id ID`.
   CPU artifact jobs here use `wandb==0.23.1`. Set `OPD_ROOT` in the
   training containers and pass the same directory as `--root` to
   pin_teacher.py and upload.py if keeping runs under a different path.
   The root must contain the models, data and any required runtime archive.
   Miles itself streams train, rollout, evaluation, performance and system
   metrics to the project while training.

The upstream README's tables are reference values. Any measured results of
this reproduction must come from the corresponding new runs.
