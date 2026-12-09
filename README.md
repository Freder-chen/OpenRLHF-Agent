# OpenRLHF-Agent

OpenRLHF-Agent is a small runtime for running and training tool-using agents with vLLM and OpenAI-compatible APIs.

## Install

OpenRLHF-Agent requires Python 3.10 or newer.

```bash
git clone https://github.com/Freder-chen/OpenRLHF-Agent.git
cd OpenRLHF-Agent
python -m pip install -e .
```

## Quick Start

Start a compatible vLLM server, then run the math example:

```bash
vllm serve Qwen/Qwen3-4B \
  --port 8009 \
  --served-model-name qwen3

python -m examples.math.runtime_demo
```

## Backends

| Backend | API |
|---|---|
| `VLLMBackend` | vLLM server-rendered messages and native token generation |
| `OpenAIChatBackend` | Chat Completions text-in/text-out API |
| `OpenAIResponsesBackend` | Responses text-in/text-out API |

## Examples

| Example | Purpose |
|---|---|
| [`examples/math/`](examples/math/) | Math inference, evaluation, and training |
| [`examples/search/`](examples/search/) | Search-agent inference, evaluation, and training |
| [`examples/robot/`](examples/robot/) | Robot inference, evaluation, and training |

See [Architecture](docs/ARCHITECTURE.md) for component responsibilities and rollout flow.

## Citation

If you find OpenRLHF-Agent helpful, please cite:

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
