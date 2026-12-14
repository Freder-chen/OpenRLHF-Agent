#!/usr/bin/env bash
# Usage: MODEL=qwen2.5|qwen3 bash examples/search/vime/prepare.sh
set -euo pipefail

EXAMPLE_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(realpath "$EXAMPLE_DIR/../../..")"

VIME_DIR="/root/vime"
MEGATRON_DIR="/root/Megatron-LM-vime"
DATASET_PATH="PeterJinGo/nq_hotpotqa_train"

case "${MODEL:-}" in
  qwen2.5)
    MODEL_PATH="Qwen/Qwen2.5-7B"
    SAVE_DIR="$PROJECT_DIR/exp/Qwen2.5-7B-Search-vime"
    MODEL_SCRIPT="qwen2.5-7B.sh"
    unset MODEL_ARGS_ROTARY_BASE
    ;;
  qwen3)
    MODEL_PATH="Qwen/Qwen3-4B-Thinking-2507"
    SAVE_DIR="$PROJECT_DIR/exp/Qwen3-4B-Thinking-Search-vime"
    MODEL_SCRIPT="qwen3-4B.sh"
    export MODEL_ARGS_ROTARY_BASE=5000000
    ;;
  *)
    echo "Set MODEL=qwen2.5 or MODEL=qwen3" >&2
    exit 1
    ;;
esac
TRAIN_DATA="$SAVE_DIR/data/train.jsonl"
CHECKPOINT_DIR="$SAVE_DIR/checkpoint"

export PYTHONPATH="$MEGATRON_DIR${PYTHONPATH:+:$PYTHONPATH}"

if [[ ! -f "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt" ]]; then
  source "$VIME_DIR/scripts/models/$MODEL_SCRIPT"
  mkdir -p "$CHECKPOINT_DIR"
  cd "$VIME_DIR"
  python tools/convert_hf_to_torch_dist.py \
    "${MODEL_ARGS[@]}" \
    --no-gradient-accumulation-fusion \
    --hf-checkpoint "$MODEL_PATH" \
    --save "$CHECKPOINT_DIR"
fi

python "$EXAMPLE_DIR/prepare_data.py" "$DATASET_PATH" "$TRAIN_DATA"
