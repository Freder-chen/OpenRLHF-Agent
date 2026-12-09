# Robot examples

Run all commands from the repository root. Use separate Conda environments for the LIBERO simulator and the agent.

## Start the simulator

Install LIBERO and download its assets in the simulator environment.

```bash
conda create -n libero python=3.8 -y
conda activate libero
python -m pip install libero==0.1.1 'huggingface-hub>=0.23' 'imageio[ffmpeg]>=2.34' \
  'Pillow>=10' fastapi==0.115.6 uvicorn==0.30.6
python -c "import libero.libero"
huggingface-cli download jadechoghari/libero-assets \
  --local-dir "$(python -c 'from libero.libero import get_libero_path; print(get_libero_path("assets"))')"
python -m examples.robot.libero.env_server --max-sessions 8 --video-dir data/robot/videos
```

Leave the server running. Check it from another terminal with `curl http://127.0.0.1:8010/health`. The `--video-dir` option enables MP4 recording.

## Run one episode

In the second terminal, set `MODEL` to the served model name, `BASE_URL` to the model API endpoint, and `API_KEY` to its key.

```bash
conda create -n openrlhf-agent python=3.10 -y
conda activate openrlhf-agent
python -m pip install -e .
python -m examples.robot.runtime_demo --backend responses \
  --model "$MODEL" --base-url "$BASE_URL" --api-key "$API_KEY"
```

The demo starts on `libero_spatial`, task `1`, initial state `0`. Use `--backend chat` for Chat Completions. For native Qwen3.8 vLLM, use `--backend vllm` and set `BASE_URL` to the server root, such as `http://127.0.0.1:8009`.

## Evaluate all tasks

Run the evaluator in the agent environment with `responses` or `chat`. Choose a new output directory.

```bash
python -m examples.robot.eval --backend responses \
  --actor-model "$MODEL" --base-url "$BASE_URL" --api-key "$API_KEY" \
  --output data/robot/eval
```

Evaluation runs 2,000 episodes across four suites (10 tasks × 50 initial states each). Spatial, Object, Goal, and Long have physical budgets of 220, 280, 300, and 520 control steps respectively. Use `--concurrency` to run multiple episodes at once. The demo and evaluator compact at 96,000 context tokens by default. Set `--compact-after-tokens 0` to disable compaction.

The evaluator writes run settings to `config.json`, one outcome per episode to `episodes.jsonl`, and message histories to `traces/`. Each video filename includes its episode’s `session_id`.

## Train with VIME

The training scripts expect VIME at `/root/vime` and Megatron at `/root/Megatron-LM-vime` and use `Qwen/Qwen3.8-27B`. Start Ray before training. If workers connect to a remote simulator, edit `LIBERO_ENV_URL` in `examples/robot/vime/train.sh`.

```bash
conda activate vime
bash examples/robot/vime/prepare.sh
bash examples/robot/vime/train.sh
```
