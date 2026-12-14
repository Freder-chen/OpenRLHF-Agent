#!/usr/bin/env bash
set -euo pipefail

EXAMPLE_DIR="$(cd -- "$(dirname -- "$0")" && pwd)"
PROJECT_DIR="$(realpath "$EXAMPLE_DIR/../../..")"

VIME_DIR="/root/vime"
MEGATRON_DIR="/root/Megatron-LM-vime"
MODEL_PATH="Qwen/Qwen3.8-27B"
LIBERO_ENV_URL="http://127.0.0.1:8010"
PRIVILEGE_RETURN_DISCOUNT="0.8"

SAVE_DIR="$PROJECT_DIR/exp/Qwen3.8-27B-LIBERO-vime"
TENSORBOARD_DIR="$SAVE_DIR/tensorboard"
TRAIN_DATA="$SAVE_DIR/data/train.jsonl"
CHECKPOINT_DIR="$SAVE_DIR/checkpoint"

if [[ ! -f "$CHECKPOINT_DIR/latest_checkpointed_iteration.txt" || ! -f "$TRAIN_DATA" ]]; then
  echo "Prepared model or data not found. Run this first:" >&2
  echo "  bash examples/robot/vime/prepare.sh" >&2
  exit 1
fi

if ! curl --fail --silent "$LIBERO_ENV_URL/health" >/dev/null; then
  echo "LIBERO environment server is not available at $LIBERO_ENV_URL" >&2
  exit 1
fi

if ! ray status >/dev/null 2>&1; then
  echo "Ray is not running." >&2
  exit 1
fi

source "$VIME_DIR/scripts/models/qwen3.5-27B.sh"
MODEL_ARGS[1]="vime_plugins.models.qwen3_5_vl"
MODEL_ARGS[2]="get_qwen3_5_vl_model_provider"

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
  --label-key episode
  --apply-chat-template
  --apply-chat-template-kwargs '{"enable_thinking":true,"preserve_thinking":true,"reasoning_effort":"medium"}'
  --rollout-shuffle
  --num-rollout 1000
  --over-sampling-batch-size 16
  --rollout-batch-size 16
  --n-samples-per-prompt 8
  --rollout-max-context-len 131072
  --rollout-max-response-len 128000
  --rollout-temperature 1.0
  --global-batch-size 128
  --balance-data
  --custom-generate-function-path examples.robot.vime.rollout.generate
  --custom-rm-path examples.robot.vime.rollout.reward_func
)

TRAIN_ARGS=(
  --tensor-model-parallel-size 4
  --sequence-parallel
  --pipeline-model-parallel-size 1
  --context-parallel-size 2
  --expert-model-parallel-size 1
  --expert-tensor-parallel-size 1
  --freeze-params-name-list 'model\.visual\.'
  --recompute-granularity full
  --recompute-method uniform
  --recompute-num-layers 1
  --use-dynamic-batch-size
  --calculate-per-token-loss
  --max-tokens-per-gpu 65536
  --log-probs-chunk-size 1024
)

ADVANTAGE_ARGS=(
  --advantage-estimator reinforce_plus_plus
  --normalize-advantages
)
if [[ -n "$PRIVILEGE_RETURN_DISCOUNT" ]]; then
  ADVANTAGE_ARGS+=(--custom-advantage-function-path examples.robot.vime.privilege_returns.compute_privilege_advantages)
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
  --lr 1e-6
  --lr-decay-style constant
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.98
  --optimizer-cpu-offload
  --overlap-cpu-optimizer-d2h-h2d
  --use-precision-aware-optimizer
)

VLLM_ARGS=(
  --rollout-num-gpus 16
  --rollout-num-gpus-per-engine 2
  --router-policy consistent_hash
  --vllm-server-concurrency 8
  --vllm-max-num-seqs 16
  --vllm-gpu-memory-utilization 0.80
  --vllm-generation-config vllm
  --vllm-enable-auto-tool-choice
  --vllm-tool-call-parser qwen3_xml
  --vllm-limit-mm-per-prompt '{"image":999}'
  --vllm-uvicorn-log-level warning
  --vllm-disable-log-stats
)

MISC_ARGS=(
  --actor-num-nodes 1
  --actor-num-gpus-per-node 8
  --attention-dropout 0.0
  --hidden-dropout 0.0
  --accumulate-allreduce-grads-in-fp32
  --attention-softmax-in-fp32
  --attention-backend flash
  --loss-mask-type qwen3_5
  --use-tensorboard
)

RUNTIME_ENV_JSON="{
  \"env_vars\": {
    \"PYTHONPATH\": \"$PROJECT_DIR:$PROJECT_DIR/src:$VIME_DIR:$MEGATRON_DIR\",
    \"CUDA_DEVICE_MAX_CONNECTIONS\": \"1\",
    \"NCCL_IB_DISABLE\": \"1\",
    \"LIBERO_ENV_URL\": \"$LIBERO_ENV_URL\",
    \"PRIVILEGE_RETURN_DISCOUNT\": \"$PRIVILEGE_RETURN_DISCOUNT\",
    \"TENSORBOARD_DIR\": \"$TENSORBOARD_DIR\",
    \"VIME_VLLM_SERVER_HEALTH_TIMEOUT_SEC\": \"900\"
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
