# Search examples

Qwen2.5 and Qwen3 search agents: inference, evaluation, and VIME training. Start the retriever from [`local_dense_retriever/README.md`](local_dense_retriever/README.md) first, and serve the model with vLLM on port 8009 using `--served-model-name qwen2.5` or `qwen3` to match `--model`.

## Inference

```bash
python -m examples.search.runtime_demo --model qwen3
```

## Evaluation

```bash
python -m examples.search.eval --model qwen2.5
python -m examples.search.eval --model qwen3
```

Evaluation covers all seven FlashRAG datasets; `--data-dir` picks one (for example `--data-dir nq`). `--retriever-url` and `--max-steps` (default 32) set the search backend and turn budget.

## VIME training

Training uses VIME's fully asynchronous rollout. `MODEL` selects the model:

```bash
MODEL=qwen2.5 bash examples/search/vime/prepare.sh
MODEL=qwen2.5 bash examples/search/vime/train.sh

MODEL=qwen3 bash examples/search/vime/prepare.sh
MODEL=qwen3 bash examples/search/vime/train.sh
```
