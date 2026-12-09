#!/usr/bin/env bash
set -euo pipefail

EXAMPLE_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(realpath "$EXAMPLE_DIR/../../..")"

VIME_DIR="/root/vime"
MEGATRON_DIR="/root/Megatron-LM-vime"
MODEL_PATH="Qwen/Qwen3.8-27B"

SAVE_DIR="$PROJECT_DIR/exp/Qwen3.8-27B-LIBERO-vime"
TRAIN_DATA="$SAVE_DIR/data/train.jsonl"
CHECKPOINT_DIR="$SAVE_DIR/checkpoint"

export PYTHONPATH="$VIME_DIR:$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt" ]]; then
  echo "Converting Qwen3.8-27B to a Megatron checkpoint..."
  source "$VIME_DIR/scripts/models/qwen3.5-27B.sh"
  MODEL_ARGS[1]="vime_plugins.models.qwen3_5_vl"
  MODEL_ARGS[2]="get_qwen3_5_vl_model_provider"
  mkdir -p "$CHECKPOINT_DIR"

  cd "$VIME_DIR"
  python tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" \
    --hf-checkpoint "$MODEL_PATH" \
    --save "$CHECKPOINT_DIR"
fi

python "$EXAMPLE_DIR/prepare_data.py" --output "$TRAIN_DATA"
