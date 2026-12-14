# Math examples

Math inference, evaluation, and training for `Qwen3-4B-Thinking-2507`.

## Inference

With a vLLM server on port 8009:

```bash
python -m examples.math.runtime_demo
```

Evaluate a Hugging Face dataset with `problem` and `answer` columns:

```bash
python -m examples.math.eval --dataset MathArena/apex_2025
```

Both commands take `--model` (default `qwen3`), `--base-url` (default `http://127.0.0.1:8009`), and `--api-key`.

## OpenRLHF training

Install, set the model and dataset paths in `openrlhf/train.sh`, then run:

```bash
python -m pip install -e .
python -m pip install "openrlhf[vllm]==0.11.0"
bash examples/math/openrlhf/train.sh
```

## VIME training

Uses one 8-GPU node for Megatron training and one for rollout. Set paths in `vime/prepare.sh` and `vime/train.sh`, then:

```bash
conda activate vime
bash examples/math/vime/prepare.sh
bash examples/math/vime/train.sh
```
