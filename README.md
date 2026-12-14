# OpenRLHF-Agent

A small runtime for running and training tool-using agents on vLLM and OpenAI-compatible APIs.

## Install

Requires Python 3.10+.

```bash
git clone https://github.com/Freder-chen/OpenRLHF-Agent.git
cd OpenRLHF-Agent
python -m pip install -e .
```

## Quick Start

Start a vLLM server, then run the math example:

```bash
vllm serve Qwen/Qwen3-4B \
  --port 8009 \
  --served-model-name qwen3

python -m examples.math.runtime_demo
```

## Backends

| Backend | API |
|---|---|
| `VLLMBackend` | vLLM server-rendered messages, native token generation |
| `OpenAIChatBackend` | Chat Completions, text and image input |
| `OpenAIResponsesBackend` | Responses API, text and image input |

Backends are stateless: every request carries the rollout's full context.

## Examples

| Example | Purpose |
|---|---|
| [`examples/math/`](examples/math/) | Math inference, evaluation, training |
| [`examples/search/`](examples/search/) | Search-agent inference, evaluation, training |
| [`examples/robot/`](examples/robot/) | Robot inference, evaluation, training |

Component responsibilities and rollout flow are in [Architecture](docs/ARCHITECTURE.md).

## Citation

```bibtex
@misc{openrlhf_agent_github,
  author={Bin Chen and Xinye Liao and OpenRLHF-Agent Contributors},
  title={OpenRLHF-Agent},
  year={2026},
  howpublished={\url{https://github.com/Freder-chen/OpenRLHF-Agent}}
}
```

CAPF was implemented using this project:

```bibtex
@article{chen2026capf,
  title={{CAPF}: Guiding Search-Agent Rollouts with Credit-Attenuated Privileged Feedback},
  author={Bin Chen and Xinye Liao and Yiming Liu and Xin Liao and Chonghan Liu},
  journal={arXiv preprint arXiv:2606.01830},
  year={2026}
}
```

## License

Apache License 2.0.
