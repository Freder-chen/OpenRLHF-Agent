#!/usr/bin/env bash
# Usage: MODEL=qwen2.5|qwen3 bash examples/search/vime/train.sh
set -euo pipefail

EXAMPLE_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(realpath "$EXAMPLE_DIR/../../..")"

VIME_DIR="/root/vime"
MEGATRON_DIR="/root/Megatron-LM-vime"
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
TENSORBOARD_DIR="$SAVE_DIR/tensorboard"
RETRIEVER_URL="http://127.0.0.1:8000/retrieve"
MAX_STEPS=32
PRIVILEGE_RETURN_DISCOUNT="0.8"

if [[ ! -f "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt" || ! -f "$TRAIN_DATA" ]]; then
  echo "Prepared model or data not found. Run this first:" >&2
  echo "  MODEL=$MODEL bash examples/search/vime/prepare.sh" >&2
  exit 1
fi

if ! ray status >/dev/null 2>&1; then
  echo "Ray is not running." >&2
  exit 1
fi

source "$VIME_DIR/scripts/models/$MODEL_SCRIPT"

CKPT_ARGS=(
  --hf-checkpoint "$MODEL_PATH"
  --ref-load "$CHECKPOINT_DIR"
  --load "$SAVE_DIR"
  --save "$SAVE_DIR"
  --save-interval 20
)

ROLLOUT_ARGS=(
  --rollout-function-path vime.rollout.fully_async_rollout.generate_rollout_fully_async
  --prompt-data "$TRAIN_DATA"
  --input-key prompt
  --label-key label
  --rollout-shuffle
  --num-epoch 1
  --rollout-batch-size 32
  --over-sampling-batch-size 64
  --n-samples-per-prompt 8
  --rollout-max-context-len 120000
  --rollout-max-response-len 120000
  --rollout-temperature 1.0
  --global-batch-size 256
  --balance-data
  --custom-generate-function-path examples.search.vime.rollout.generate
  --custom-rm-path examples.search.vime.rollout.reward_func
)

TRAIN_ARGS=(
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --context-parallel-size 4
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --no-gradient-accumulation-fusion
  --use-dynamic-batch-size
  --calculate-per-token-loss
  --max-tokens-per-gpu 32768
)

ADVANTAGE_ARGS=(
  --advantage-estimator reinforce_plus_plus
  --normalize-advantages
)
if [[ -n "$PRIVILEGE_RETURN_DISCOUNT" ]]; then
  ADVANTAGE_ARGS+=(
    --custom-advantage-function-path examples.search.vime.privilege_returns.compute_privilege_advantages
  )
fi

POLICY_ARGS=(
  --use-kl-loss
  --kl-loss-coef 1e-5
  --kl-loss-type k2
  --entropy-coef 0.0
  --eps-clip 0.2
  --eps-clip-high 0.28
  --use-tis
)

OPTIMIZER_ARGS=(
  --optimizer adam
  --lr 5e-7
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
)

VLLM_ARGS=(
  --rollout-num-gpus 8
  --rollout-num-gpus-per-engine 1
  --vllm-server-concurrency 32
  --vllm-max-num-seqs 32
  --vllm-max-model-len 120000
  --vllm-gpu-memory-utilization 0.9
  --vllm-uvicorn-log-level warning
)

MISC_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node 8
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --use-tensorboard
)

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"$PROJECT_DIR:$PROJECT_DIR/src:$VIME_DIR:$MEGATRON_DIR\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_IB_DISABLE\": \"1\",
    ${MODEL_ARGS_ROTARY_BASE:+\"MODEL_ARGS_ROTARY_BASE\": \"$MODEL_ARGS_ROTARY_BASE\",}
    \"MODEL\": \"$MODEL\",
    \"RETRIEVER_URL\": \"$RETRIEVER_URL\",
    \"MAX_STEPS\": \"$MAX_STEPS\",
    \"PRIVILEGE_RETURN_DISCOUNT\": \"$PRIVILEGE_RETURN_DISCOUNT\",
    \"TENSORBOARD_DIR\": \"$TENSORBOARD_DIR\"
  }
}"

ray job submit --address="http://127.0.0.1:8265" \
  --runtime-env-json="$RUNTIME_ENV_JSON" \
  -- python "$VIME_DIR/train_async.py" \
  "${MODEL_ARGS[@]}" \
  "${CKPT_ARGS[@]}" \
  "${ROLLOUT_ARGS[@]}" \
  "${TRAIN_ARGS[@]}" \
  "${ADVANTAGE_ARGS[@]}" \
  "${POLICY_ARGS[@]}" \
  "${OPTIMIZER_ARGS[@]}" \
  "${VLLM_ARGS[@]}" \
  "${MISC_ARGS[@]}"
