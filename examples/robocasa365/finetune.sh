#!/usr/bin/env bash
# Fine-tune GR00T N1.7 on RoboCasa365 pretrain_human300 with multi-node DDP (one GPU per node).
# Run one copy per node, e.g. under Slurm:  srun --ntasks=$SLURM_NNODES --ntasks-per-node=1 bash finetune.sh
# Required env: DATA_DIR (output of link_datasets.py), OUTPUT_DIR, MASTER_ADDR (hostname of the first node).
# Rerunning with the same OUTPUT_DIR resumes from the last checkpoint.
set -euo pipefail
: "${DATA_DIR:?}" "${OUTPUT_DIR:?}" "${MASTER_ADDR:?}"
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
NNODES=${SLURM_NNODES:-${NNODES:?}}
NODE_RANK=${SLURM_NODEID:-${NODE_RANK:?}}
DATASET_PATH=$(find "$DATA_DIR" -mindepth 1 -maxdepth 1 -type d | sort | paste -sd: -)
RESUME=""
if compgen -G "$OUTPUT_DIR/checkpoint-*" > /dev/null; then RESUME="--resume_from_checkpoint"; fi
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$HERE/../.."
torchrun \
  --nnodes="$NNODES" --nproc_per_node=1 --node_rank="$NODE_RANK" \
  --rdzv_id="${SLURM_JOB_ID:-0}" --rdzv_backend=c10d --rdzv_endpoint="$MASTER_ADDR:${MASTER_PORT:-29500}" \
  "$HERE/launch_finetune_ddp.py" \
    --base_model_path nvidia/GR00T-N1.7-3B \
    --dataset_path "$DATASET_PATH" \
    --embodiment_tag ROBOCASA_PANDA_OMRON \
    --modality_config_path "$HERE/robocasa365_panda_omron_h16_config.py" \
    --num_gpus "$NNODES" \
    --output_dir "$OUTPUT_DIR" \
    --save_steps 10000 --save_total_limit 6 \
    --max_steps 60000 \
    --warmup_ratio 0.05 --weight_decay 1e-5 --learning_rate 1e-4 \
    --global_batch_size 512 \
    --dataloader_num_workers 8 \
    --ds_weights_alpha 0.4 \
    --color_jitter_params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
    --tune_visual \
    $RESUME
