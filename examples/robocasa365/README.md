# GR00T N1.7 on RoboCasa365

Fine-tuning and evaluation recipe for the GR00T N1.7 entry on the
[RoboCasa365 leaderboard](https://robocasa.ai/leaderboard.html).

Checkpoint: [sepnasiriany/gr00t-n1.7-robocasa365-pretrain-human300](https://huggingface.co/sepnasiriany/gr00t-n1.7-robocasa365-pretrain-human300)

## Results

50 target tasks x 30 episodes, pretrain kitchens (`split=pretrain`), RoboCasa 1.0.1, checkpoint 60000.

| Atomic seen | Composite seen | Composite unseen | Overall |
|---|---|---|---|
| 65.4 | 13.5 | 6.0 | 29.8 |

## Setup

Two environments, as for the other simulation benchmarks in this repository:

- Training and policy server: the standard GR00T N1.7 install (see the top-level README).
- Simulator: `bash gr00t/eval/sim/robocasa365/setup_RoboCasa365.sh`, plus the RoboCasa365 assets and
  the `pretrain_human300` datasets from the [RoboCasa documentation](https://robocasa.ai/docs/introduction/installation.html).

## Data

Training uses only the `pretrain_human300` datasets (300 tasks, 100 human demonstrations each), unaltered.
`link_datasets.py` builds the directory that training reads: one folder per task with symlinks to the
original data and videos and a writable copy of the metadata.

```bash
python examples/robocasa365/link_datasets.py /path/to/n17_data/pretrain_human300   # in the simulator environment
```

## Fine-tuning

```bash
export DATA_DIR=/path/to/n17_data/pretrain_human300 OUTPUT_DIR=/path/to/run
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 bash examples/robocasa365/finetune.sh
```

| Setting | Value |
|---|---|
| Base model | `nvidia/GR00T-N1.7-3B` |
| Steps | 60,000 |
| Global batch size | 512 (16 GPUs x 32) |
| Learning rate | 1e-4, cosine decay, 5% warmup |
| Weight decay | 1e-5 |
| Trainable | vision encoder (`--tune_visual`), projector, diffusion action head; language model frozen |
| Action horizon | 16 steps (`robocasa365_panda_omron_h16_config.py`) |
| Dataset weighting | `--ds_weights_alpha 0.4` |

We trained on 16 NVIDIA GH200 nodes (one 96 GB GPU each) in about 14 hours; a batch of 32 per GPU with the
vision encoder unfrozen uses about 84 GB. `launch_finetune_ddp.py` runs the standard `launch_finetune.py` with
plain DDP instead of DeepSpeed. Unfreezing the vision encoder matters: with it frozen the same recipe scores
22.9 overall (53.2 / 9.8 / 2.1).

## Evaluation

```bash
MODEL_PATH=/path/to/run/checkpoint-60000 OUT_DIR=/path/to/eval \
SERVER_PYTHON=/path/to/train_env/bin/python SIM_PYTHON=/path/to/sim_env/bin/python \
bash examples/robocasa365/eval.sh
```

This runs `eval_robocasa365.py` over the `target50` task set and writes
`<OUT_DIR>/evals/pretrain/<task>/stats.json` and rollout videos. Set `SHARD=i/n` to split the tasks over `n`
parallel jobs with different `PORT`s. The reported numbers use 256x256 camera rendering
(`ROBOCASA365_CAMERA_RESOLUTION=256`, the resolution the datasets were recorded at), 16 executed action steps
per inference and 4 denoising steps. Each split's score is the mean of its per-task success rates; the overall
score is the mean over all 50 tasks.
