#!/usr/bin/env bash
set -euo pipefail

EXAMPLE_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(realpath "$EXAMPLE_DIR/../../..")"

VIME_DIR="/root/vime"
MEGATRON_DIR="/root/Megatron-LM-vime"
MODEL_PATH="Qwen/Qwen3-4B-Thinking-2507"
DATASET_PATH="PeterJinGo/nq_hotpotqa_train"
SAVE_DIR="$PROJECT_DIR/exp/Qwen3-4B-Thinking-Search-vime"
TRAIN_DATA="$SAVE_DIR/data/train.jsonl"
CHECKPOINT_DIR="$SAVE_DIR/checkpoint"

export PYTHONPATH="$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"
export MODEL_ARGS_ROTARY_BASE=5000000

if [[ ! -f "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt" ]]; then
  source "$VIME_DIR/scripts/models/qwen3-4B.sh"
  mkdir -p "$CHECKPOINT_DIR"
  cd "$VIME_DIR"
  python tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" \
    --no-gradient-accumulation-fusion \
    --hf-checkpoint "$MODEL_PATH" \
    --save "$CHECKPOINT_DIR"
fi

python "$PROJECT_DIR/examples/search/vime/prepare_data.py" "$DATASET_PATH" "$TRAIN_DATA"
