#!/usr/bin/env bash
# Learner side. Listens on 127.0.0.1:18120 and blocks until insert_rollout dials in.
set -euo pipefail
ROOT=/root/disk/Residual-RL/Insert/real-online
D=/root/disk/Residual-RL/EXPO-FT-libero90-task1
E="$D/expo-ft"
DEFAULT_RUN=insert_real_sft50000_seed7
# A new experiment gets its own directory. Resume targets an explicitly
# named run (or the original run for pre-existing launch commands).
RUN_NAME="${DEFAULT_RUN}_$(date -u +%Y%m%dT%H%M%S%N)"
for arg in "$@"; do
  case "$arg" in --resume|--resume=true|--overwrite|--overwrite=true) RUN_NAME="$DEFAULT_RUN" ;; esac
done
SFT="$D/checkpoints/sft/expo_pi05_insert_gripper_direction_lora/insert_pi05_gripper_direction_30k_seed0/50000"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export WANDB_MODE=offline
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="$ROOT:$E${PYTHONPATH:+:$PYTHONPATH}"
cd "$E"
"$D/.venv/bin/python" "$ROOT/patches/apply_expo_ft_insert.py"
exec "$D/.venv/bin/python" -u "$ROOT/train_insert_real.py" \
  --config_task="$ROOT/configs/insert_real.py" \
  --dataset_path="$D/data/hf_lerobot/local/insert_gripper_direction" \
  --num_data=15 \
  --config=configs/model/expo_ft_pi_config.py \
  --config.edit_scale=0.02 \
  --config.pi05_config_name=expo_pi05_insert_gripper_direction_lora \
  --config.pi05_weight_loader_path="$SFT/params" \
  --config.pi05_assets_dir="$SFT/assets" \
  --config.pi05_asset_id=local/insert_gripper_direction \
  --run_name="${INSERT_RUN_NAME:-$RUN_NAME}" \
  --output_dir="$ROOT/runs" \
  --client_host=127.0.0.1 \
  --client_port=18120 \
  --seed=7 \
  --fsdp_devices=1 \
  --replan_steps=8 \
  --update_type=episode \
  --num_updates=6 \
  --offline_ratio=0 \
  --batch_size=64 \
  --utd_ratio=20 \
  --critic_sampling=stratified \
  --noprefetch_update_batches \
  --checkpoint_model \
  --checkpoint_buffer \
  --checkpoint_interval=2000 \
  --notqdm \
  "$@"
