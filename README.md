# Qwen3.5-35B-A3B self-distillation with Miles

**[新集群接手指南 · ONBOARD.md](ONBOARD.md)** covers the exact handoff point,
setup from an empty filesystem, Slurm/Pyxis commands, checkpoint recovery,
W&B archival and completion checks. Start there if you are taking over the run.

This repository contains the launcher, verification tools and documentation.
The [upstream example](https://github.com/radixark/miles/tree/7780d4afbb6b50a4ec465a0b027cbc5efb826753/examples/on_policy_distillation/qwen3_5_35b_selfdistill)
lives in an independent, ignored checkout in `.deps/miles`. Bootstrap pins and
checks Miles commit `7780d4afbb6b50a4ec465a0b027cbc5efb826753`.

```bash
bash reproduction/bootstrap.sh
python3 -B -m unittest discover -s reproduction -v
```

These checks need Git, Bash and Python 3.11+ and submit no jobs. The upstream
shell launchers supply the recipe, reward functions, model spec and evaluation.
The training plan is 20 teacher updates followed by two 12-update students.
Both students start from the base model and use teacher update 5.
The [W&B project](https://forge.coreweave.com/wandb/nvidia-nemo-framework/miles-opd)
contains the split, converted base and interrupted pilot. Full teacher and
student results are outstanding.
