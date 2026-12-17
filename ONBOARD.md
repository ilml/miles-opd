# 在新集群接手 Qwen3.5-35B-A3B 自蒸馏

**从 Phase 1 的第 0 轮开始。** 2026-12-16 交接时，旧集群的教师、pure 和 grounded 三个排队作业均已取消，队列已清空。早期 [2 小时试跑](https://forge.coreweave.com/wandb/nvidia-nemo-framework/miles-opd/runs/hojyfyr8) 完成了基座评测和一次参数更新，随后超时，W&B 显示 `crashed`。没有已保存的教师权重。两个学生只做过参数校验。**不要从第 1 轮续跑，也不要直接开始 Phase 2。**

接手 agent 先查新集群的硬件、调度权限、网络和共享盘。按第 1 至 4 节启动训练，记下每次作业 ID 和 W&B run ID。每次作业结束都执行第 5 节，超时按第 6 节处理。交付前逐项核对第 7 节。只在用户指定的新集群提交，旧集群保持停止。

## 1. 固定实验和选择硬件

- 上游 [Miles 示例](https://github.com/radixark/miles/tree/7780d4afbb6b50a4ec465a0b027cbc5efb826753/examples/on_policy_distillation/qwen3_5_35b_selfdistill) 固定在 `7780d4afbb6b50a4ec465a0b027cbc5efb826753`。只把本仓库的复现脚本和文档推到 [ilml/miles-opd](https://github.com/ilml/miles-opd)。Miles 保持独立 checkout，训练直接使用其中的脚本、模型、奖励函数和评测配置。
- 保持原 recipe。允许改路径、集群启动方式、硬件必需的拓扑和内核配置，以及临近时限的额外保存。不要改训练参数、评测频率、数据划分、奖励或教师选择。不要用公开教师代替本次训练。
- 每个训练作业 8 卡。教师完成后两个学生可并行，计划峰值 16 卡。所有任务合计同时最多 1,024 卡。不要让两个作业同时写同一个阶段目录。
- 唯一上报项目为 [nvidia-nemo-framework/miles-opd](https://forge.coreweave.com/wandb/nvidia-nemo-framework/miles-opd)。API 用 `https://api.wandb.ai`。在新集群安全配置该用户的私有 `~/.netrc`，权限 600，包含 `machine api.wandb.ai`。确认有项目读写权限。避免把密钥放进仓库、参数、环境打印、Ray JSON 或日志。上游脚本开启了 shell 跟踪，包装器会移除 `WANDB_API_KEY`。

| OPD_PROFILE | 每个训练作业 | 上游脚本和必要适配 | 已验证范围 |
|---|---|---|---|
| `gb` | GB200/GB300，2 节点 × 4 卡，同一 NVLink 域 | Phase 1 将 1×8 映射到 2×4，使用 Blackwell 的 `trtllm_mha` 和 `flashinfer_cutlass`，保留 alltoall 和 0.8。Phase 2 用 `phase2_gb200.sh` 的 flex 和 0.7 | 旧集群 GB300 完成转换、教师一次更新和两种学生的参数校验 |
| `h200` | 单节点 8×H200 | 原生 `phase1_rlvr_teacher.sh` 和 `phase2_opd_selfdistill.sh`，FA3、alltoall、0.8 | 新包装器只做了离线参数测试 |
| `b200` | 单节点 8×B200/B300 | Blackwell 后端同 `gb`，拓扑为 1×8 | 新包装器只做了离线参数测试 |

其余拓扑先核对上游兼容性。不要缩短序列、改样本数或缩小模型来适配机器。新集群需要兼容 CUDA 13 的驱动、充足的主机内存供 CPU optimizer offload 使用、持久共享盘和节点本地 /tmp。镜像构建建议留出至少 100 GB 本地空间。原始权重和转换后的基座各约 71 GB，完整训练还有 10 个常规保存点和额外恢复点，建议为带优化器的多份检查点预留数 TB，第一次保存后按实际字节数复核配额。

## 2. 新集群的工作目录

以下命令均从仓库根目录执行。示例用 Bash 5.1+、Python 3.11+、Git、Slurm 和 Pyxis/Enroot。若站点只允许 broker 或其他调度器，先读第 8 节。把代码和私有日志放在计算节点可读的共享 home，把大文件放到用户有写权限的独立目录。路径不含空格。新实验使用空目录，续跑时保留同一目录。

```bash
umask 077
git clone https://github.com/ilml/miles-opd.git
cd miles-opd
unset MILES_DIR WANDB_API_KEY WANDB_RUN_ID WANDB_RESUME RAY_ADDRESS OPD_KL_COEF
bash reproduction/bootstrap.sh
git rev-parse HEAD
git -C .deps/miles rev-parse HEAD
python3 -B -m unittest discover -s reproduction -v
python3 -c 'import netrc; assert netrc.netrc().authenticators("api.wandb.ai")'
```

以下是站点配置示例。替换共享盘路径、账号和分区，按上表选择硬件。重新登录后恢复这些环境变量。不要将私有站点配置提交到 Git。

```bash
export OPD_STORE="/path/to/shared/storage/$USER/qwen35-opd-01"
export OPD_LOGS="$HOME/opd-logs/qwen35-opd-01"
export OPD_ACCOUNT="your-slurm-account"    # 站点有默认账号时可 unset
export OPD_CPU_PARTITION=cpu
export OPD_GPU_PARTITION=batch
export OPD_PROFILE=gb
export OPD_TRAIN_TIME=04:00:00            # HH:MM:SS，按新站点分区上限设置
export OPD_CPU_TIME=12:00:00
export OPD_CONVERT_TIME=02:00:00
export OPD_RECOVERY=1
export OPD_SEGMENT=2                      # 仅当站点支持 --segment 且可保证同域
mkdir -p "$OPD_STORE" "$OPD_LOGS"
bash reproduction/submit.sh --dry-run train
```

`--dry-run` 只打印计划，依赖中的 123456 是占位 ID。若无 `--segment`，执行 `unset OPD_SEGMENT`，用站点提供的拓扑约束保证同域。混合架构分区请为镜像构建和抽取配置 `OPD_CPU_CONSTRAINT`，为转换和训练配置 `OPD_CONSTRAINT`，两者分别传给 Slurm 的 CPU 和 GPU 作业。脚本使用 `--exclusive` 和每节点一个任务。默认挂载仓库（含 .deps）到 `/opd` 只读，`$OPD_STORE` 到 `/storage/miles-opd` 可写，归档任务另挂 `$OPD_LOGS` 到 `/opd-logs` 只读。所有节点须看到同一套路径。Pyxis 须让训练和 W&B 容器能读取自己的 `~/.netrc`。

## 3. 准备镜像、数据和基座

每条 `submit.sh` 命令都**异步**提交，返回作业 ID。依赖的前置步骤须先显示 `COMPLETED` 和退出码 `0:0`。以下命令中的 JOB 是上一步返回的数字。只看单个日志和明确的文件，避免在共享盘上遍历目录。

```bash
sacct -j "$JOB" -o JobID,JobName,State,ExitCode,Elapsed
tail -n 25 "$OPD_LOGS/slurm-$JOB.out"
```

### 3.1 镜像和原始输入

使用 `radixark/miles:dev-202612160139`。以下是两个平台的 OCI manifest，每次只选与 GPU 主机 CPU 架构相符的一个。已核对两者的镜像构建输入标签。旧集群实际运行的是 ARM64 版本。

| 架构 | manifest SHA-256 | 默认共享盘文件 |
|---|---|---|
| arm64 | `5bdf935691e4c9d9b663d57af92360260070574ff65db4a9964aa58422007642` | `miles-5bdf935691e4.sqsh` |
| amd64 | `64754433b13e6fbdb0088c6e59109ca64e2015117860fdb89c36b326d964e361` | `miles-64754433b13e.sqsh` |

优先复用同摘要的现有镜像。可设置 `OPD_IMAGE` 为 GPU 主机上的绝对 .sqsh 路径。若需抽取 runtime，确保该文件也以表中的默认文件名出现在 `$OPD_STORE`。没有镜像时运行 `stage`。构建和抽取必须在与 GPU 主机**同一 CPU 架构**的节点上执行，默认 CPU 镜像为 `python:3.12-slim`，可用 `OPD_CPU_IMAGE` 指向站点已有的等价镜像。CPU 作业需按用途访问 Debian、Docker Hub、HF、PyPI 和 W&B，训练节点需能访问 W&B 和彼此的 Ray/NCCL 端口。

```bash
bash reproduction/submit.sh prepare
bash reproduction/submit.sh stage         # 仅新建镜像时运行，可与 prepare 并行
# 等 stage 完成后执行。Pyxis 把用户 home 挂到 /root 时需要这一步
bash reproduction/submit.sh extract
```

- `stage` 校验各 OCI layer，在 /tmp 解包，再发布一个 .sqsh。`extract` 从镜像中抽出原版 Megatron-LM 和 torchtitan，写入 `<架构>-deps-<摘要前12位>.tar.gz`。默认执行抽取。仅当确认 Pyxis 使用 `--container-mount-home` 后仍可访问镜像内的 `/root/Megatron-LM` 时才跳过。旧环境为 PyTorch `2.14.1+cu130`、SGLang `1.0.1.dev105+ga03f0d70`、Ray `2.58.2`、Megatron-LM `e82afba6b7ea5a4e4c0845ff1ba5d6566bfc7b37`。
- `prepare` 固定 HF `Qwen/Qwen3.5-35B-A3B` 的 `2508b2437e382c605eb0fc52b83f5545960f6b4a` 和 `zhuzilin/dapo-math-17k` 的 `2e65612930298bde4c5d58fd97b3f23a483aaff9`。它校验原始文件并运行上游 `make_split.py`。日志应有 `train=16886 eval=512 seed=42 eval_md5=4e3256d828144d5dbaf5ece52041ff4f` 和 `Inputs ready`。MD5 按上游算法不含末尾换行。
- [已有输入归档](https://forge.coreweave.com/wandb/nvidia-nemo-framework/miles-opd/runs/mg69i7z6) `qwen35-dapo-split:v0` 只有输入清单和 3 个 JSONL。即使复用基座，仍需 `prepare` 取得原始 HF 权重与 tokenizer。

### 3.2 选择一种基座准备方式

优先复用 [已转换的基座](https://forge.coreweave.com/wandb/nvidia-nemo-framework/miles-opd/runs/zyxdupo6)。在 `prepare` 完成后运行下面一条命令。

```bash
bash reproduction/submit.sh restore
```

`restore` 使用 `wandb==0.23.1`，读取 `nvidia-nemo-framework/miles-opd/qwen35-base:v0`。交接时确认状态为 `COMMITTED`，artifact digest 为 `01bb981a5d4f5c631a05146ad195dfd0`，共 4 个文件，71,108,425,076 字节。脚本校验摘要、文件、tracker 和后端后才发布到 `models/Qwen3.5-35B-A3B_torch_dist`。已有目标会被保留，失败的临时目录保留供排查。

若新集群无法下载该 artifact，可在镜像和输入均就绪、目标目录尚不存在时执行 `bash reproduction/submit.sh convert`。这是单节点单进程 GPU 作业，调用上游 `convert_gb200.sh`。不要同时运行 restore 和 convert。两条路径都应通过以下检查，再提交训练。

```bash
base="$OPD_STORE/models/Qwen3.5-35B-A3B_torch_dist"
test -s "$OPD_STORE/inputs.json" &&
test -s "$OPD_STORE/models/Qwen3.5-35B-A3B/config.json" &&
test -s "$OPD_STORE/data/dapo_train.jsonl" &&
test -s "$OPD_STORE/data/dapo_eval.jsonl" &&
test "$(cat "$base/latest_checkpointed_iteration.txt")" = release &&
test -s "$base/release/.metadata" && test -s "$base/release/__0_0.distcp" &&
echo 'Base and inputs ready'
```

## 4. 提交教师和两个依赖作业

先查本人队列、确认没有同一阶段的活跃作业。首次从空的训练目录执行一次。

```bash
bash reproduction/submit.sh train
```

返回 `teacher=<ID>`、`pure=<ID>`、`grounded=<ID>`。两个学生各自指定 `afterok:<教师ID>`。如果提交到一半失败，先查队列，只补缺少的作业，例如 `bash reproduction/submit.sh grounded "$TEACHER_JOB"`。若有运行中的教师，禁止重提整套训练。

| 阶段 | 初始模型与奖励 | 更新数 | 常规保存的零基 ID | 最终 tracker |
|---|---|---:|---|---:|
| teacher | 基座，RLVR / GRPO 正确性奖励 | 20 | 4、9、14、19 | 19 |
| pure | 基座学生，训练任务奖励为 0，仅教师反向 KL | 12 | 4、9、11 | 11 |
| grounded | 基座学生，正确性奖励加教师反向 KL | 12 | 4、9、11 | 11 |

教师全部完成后，`pin_teacher.py` 将 `teacher-step5/iter_0000004` 链接到 `teacher/iter_0000004`，并在 `teacher-step5` 写独立 tracker `4`。两个学生都用这个**父目录**作为 `--opd-teacher-load`。直接给 iter 子目录会导致教师加载失败并可能静默退回基座。不要改写教师自己的 tracker 或让学生加载最终第 20 轮权重。

日志位于 `$OPD_LOGS/slurm-<ID>.out`。两节点模式应出现 `Ray ready on` 和两个不同的同域节点。找到 `View run` 对应的训练 run ID，检查 W&B 已在线记录标量。首次完整评测包含 512 道题，首个 loss 可能在启动一个多小时后才出现。纯蒸馏的 `rollout/raw_reward=0` 符合预期，评测依然使用真实数学正确率。若学生 `train/opd_reverse_kl` 持续接近零，检查教师加载路径和教师、学生的 log probabilities。

## 5. 每次作业结束都要归档

Miles 直接上报训练、rollout、eval、性能和系统指标。另用 CPU 作业归档检查点、脱敏日志、事件和评测 YAML。每个训练尝试记录阶段、Slurm ID、训练 run ID、加载的 iteration、已保存的 iteration、退出状态和归档版本。不要把 archive run ID 当成训练 run ID。提供下列变量后执行，`ITER` 是已发布的零基保存编号。

```bash
# 用真实的 PHASE、JOB、RUN、ITER 替换变量。每个已发布的 iteration 各执行一次
bash reproduction/submit.sh archive "$PHASE" "$ITER" --train-run-id "$RUN"
# 该次训练停止后，下一次启动前，先归档完整事件和日志
bash reproduction/submit.sh archive "$PHASE" --events-only --train-run-id "$RUN" --log "/opd-logs/slurm-$JOB.out"
# 按训练 run ID 回查远端历史，可在同一命令中传多个 ID
bash reproduction/submit.sh history "$RUN"
```

- 从训练日志和 tracker 确认发布成功，包含额外恢复点。归档脚本会验证 `iter_XXXXXXX` 的模型文件和 `rollout/<ID>` 的恢复状态，重建指向该 ID 的 tracker。可先在 `archive` 参数末尾加 `--dry-run`，只在 CPU 作业中检查文件清单。每个实际归档任务都要在输出中看到 `Verified nvidia-nemo-framework/miles-opd/...`，表示远端 manifest 已比对成功。
- 若超时前未产生 checkpoint，仍要归档事件和日志。只有日志时将 `--events-only` 换成 `--logs-only`。下一次启动会轮换 events 目录，等该次事件归档成功后再重启。原试跑已有 `qwen35-teacher-hojyfyr8-logs:v0` 和 `qwen35-teacher-hojyfyr8-events:v0`。
- 新生成的输入可用 `bash reproduction/submit.sh archive inputs --log "/opd-logs/slurm-$PREP_JOB.out"`。若重新转换了基座，使用 `bash reproduction/submit.sh archive base --log "/opd-logs/slurm-$CONVERT_JOB.out"`。复用的旧版本无需重复上传。私有凭证、模型文件和原始日志都不要提交到 Git。

## 6. 超时与恢复

1. 每个 4 小时作业默认在距时限约 75 分钟时写一次 Miles `--save-trigger-sentinel`。下一个完整更新结束时才保存，无法保证一定赶上超时。常规保存和评测间隔仍是 5。调度器时限以 `SLURM_JOB_END_TIME` 为准，缺失时用提交的时长。更长时限可用 `OPD_TRAIN_TIME` 设置。
2. 确认作业已结束，按第 5 节归档。检查 `$OPD_STORE/$PHASE/latest_checkpointed_iteration.txt` 和对应的模型、rollout 文件。未发布任何 checkpoint 时从 0 重跑。若只看到残缺文件，先保留现场，使用干净的阶段目录。不要手工推进 tracker。
3. 教师未完成时，确认旧学生作业仍在等待失败的依赖，按站点规则只处理这两条失效依赖。确认它们不会启动后，再用相同的 `OPD_STORE` 执行 `bash reproduction/submit.sh train`，得到新的教师 ID 和两个新的依赖。也可单独提交 `teacher`，给 `pure`、`grounded` 传入新教师 ID。若只有一个学生超时，教师已成功，则只执行 `bash reproduction/submit.sh pure` 或 `bash reproduction/submit.sh grounded`。
4. 上游将当前阶段输出目录同时传给 `--load` 和 `--save`。检查恢复日志是否加载了预期 iteration，下一轮从其后开始。上游会先重评已加载的迭代。不同尝试可能重复部分步骤，保留各自记录，在最终曲线中标明断点。
5. **最后一次保存早于最后一次评测。** 若作业超时时 tracker 已为 19 或 11，先查 W&B 最终 eval 和作业日志。直接重提可能执行零轮并跳过评测，包装器会拒绝这种空跑。缺少末次评测时，保留原结果，在新根目录准备同一套输入、镜像和前一个完整检查点（模型、同 ID 的 rollout 状态、对应 tracker 和已有第 5 轮教师）。若恢复学生，保留已完成教师和固定链接。重新跑末段、评测、归档并注明重跑范围。若只有链接发布失败，核实教师训练和末次评测完整后可运行 `python3 reproduction/pin_teacher.py --root "$OPD_STORE"`，再单独提交缺失的学生。

## 7. 交付检查

- 核对固定参数。每轮 32 个 prompt × 8 个样本，global batch 256，每轮 1 次更新，学习率 `1e-5`，最大回复 24,576 tokens，TP2 / PP1 / CP2 / EP8 / ETP1。学生 `--opd-type megatron --opd-kl-coef 0.2`。评测固定为 512 条、温度 0.6、top-p 0.95。不要跳过初始评测。
- 用 `history` 按各自的 `train/step`、`rollout/step`、`eval/step` 核对数据。基座评测是 0，教师后续为 4、9、14、19，学生为 4、9、11。不要拿 W&B 全局 `_step` 当更新数。核对每轮 `train/loss`、`train/grad_norm`、`rollout/raw_reward`、回复长度、学生 `train/opd_reverse_kl` 及每次 `eval/dapo_heldout` 和截断比例。
- 检查教师 20 次、每名学生 12 次更新的完整记录、末次评测、成功退出、最终 tracker、固定教师链接、每个保存点和每次尝试的归档。用真实 run 链接、测得的正确率和长度比较三条曲线。上游 README 的数字仅作参考。

## 8. 只有 broker 或其他调度器时

遵守新站点的提交方式。上面的 `submit.sh` 用于允许直接调用 Slurm 的站点。若必须使用 broker，将下表映射到其容器作业接口，保持第 2 节的挂载和 `/opd` 工作目录。在容器内使用 `OPD_ROOT=/storage/miles-opd`，传入 `SLURM_JOB_ID` 或作业系统提供的唯一数字 ID，给训练容器传入 `OPD_PROFILE`、`OPD_RECOVERY=1`、实际的 `OPD_WALL_SECONDS` 和 `BRR_HEAD_NODE`。后者是第一个节点能被所有节点解析到的主机名。若站点设置了别的 `MILES_DIR` 或 `MEGATRON_PATH`，先 unset。CPU 和 GPU 镜像、CPU 架构和第 3 节相同。

| 任务 | 容器命令 | 资源与依赖 |
|---|---|---|
| 准备 | `bash /opd/reproduction/cpu.sh prepare` | CPU 单任务，其他动作可换成 stage、extract、restore、archive、history，参数与上文相同 |
| 本地转换 | `bash /opd/reproduction/convert.sh` | 单个 GPU 节点，单进程，只在未恢复基座时使用 |
| 双节点 worker | `bash /opd/reproduction/run.sh teacher worker` | 节点偏移 1，4 GPU，1 个任务，作为服务与 head 并发 |
| 训练 head | `bash /opd/reproduction/run.sh teacher head` | 节点偏移 0，1 个任务，双节点每节点 4 GPU，单节点 8 GPU 只跑 head |

例如提供 `slurm_submit_steps` 的站点，双节点作业设置 `nodes=2, gpus_per_node=4, exclusive=true`，按站点要求配置同域。依次传入 worker、head 两个 step，每步 `nodes=1, ntasks=1, ntasks_per_node=1, gpus_per_node=4`，`relative` 分别为 1 和 0。最后的 head 是主任务，等 Ray 返回并传播退出状态，随后由调度器结束 worker。若容器需要命名，每个作业的每个 step 使用独立名字。将两条命令中的 teacher 分别换成 pure 和 grounded，各自提交一份 `dependency=afterok:<教师ID>` 的独立作业。不要在旧集群执行这些步骤。
