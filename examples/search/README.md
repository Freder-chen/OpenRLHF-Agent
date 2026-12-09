# Search examples

The Qwen2.5 and Qwen3 examples contain inference and evaluation programs. Start the retriever described in [`local_dense_retriever/README.md`](local_dense_retriever/README.md) before running them.

## Inference

```bash
python -m examples.search.qwen2p5.runtime_demo
python -m examples.search.qwen3.runtime_demo
```

## VIME training

Training uses VIME's fully asynchronous rollout. The scripts expect VIME at `/root/vime` and Megatron at `/root/Megatron-LM-vime`.

Prepare and train Qwen2.5:

```bash
bash examples/search/qwen2p5/prepare.sh
bash examples/search/qwen2p5/train.sh
```

Prepare and train Qwen3:

```bash
bash examples/search/qwen3/prepare.sh
bash examples/search/qwen3/train.sh
```
