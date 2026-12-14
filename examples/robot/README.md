# Robot

LIBERO and RoboDojo adapters for `AgentRuntime` / `AgentSession`, backed by HTTP simulator servers. Install per the [agent README](../../README.md#install) and run commands from the repository root. `runtime_demo.py` and `eval.py` drive both simulators through the Responses API; `vime/` trains LIBERO only. `common.py` holds the shared HTTP session client and quaternion check; each simulator's `client.py` holds its prompt, HTTP client, and agent environment; `protocol.py` the tool schema, control limits, and validation; `env_server.py` simulation, observations, recordings, and HTTP sessions.

## Servers

Needs LIBERO and its assets, or RoboDojo with Isaac Sim / Isaac Lab.

### LIBERO

```bash
python -m examples.robot.libero.env_server \
  --port 8010 --video-dir data/robot/videos
```

`--max-sessions` sets capacity.

### RoboDojo

```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OMNI_KIT_ACCEPT_EULA=YES OMNI_KIT_ALLOW_ROOT=1
CUDA_VISIBLE_DEVICES=0 python -m examples.robot.robodojo.env_server \
  --robodojo-root /path/to/RoboDojo --port 8010 \
  --video-dir data/robot/robodojo/videos
```

Each session gets its own isolated Isaac worker on `--device-id`, and the worker stops when the session closes. `--max-sessions` (default 1) caps concurrent episodes; excess requests wait for a free slot. Episodes never affect each other. Size capacity by GPU memory. Both servers expose `GET /health` (RoboDojo also reports worker states). Recordings are optional and server-side: `--video-dir` for videos, plus RoboDojo's `--log-dir` for per-session action logs and worker output.

## Demo and Evaluation

Set `MODEL`, `BASE_URL`, and `API_KEY` for a Responses-compatible endpoint. Both commands take a `libero` or `robodojo` subcommand with options after it, keep history client-side, and default `--env-url` to `http://127.0.0.1:8010`; running both servers needs distinct `--port` values and matching `--env-url`.

### LIBERO

```bash
python -m examples.robot.runtime_demo libero \
  --model "$MODEL" --base-url "$BASE_URL" --api-key "$API_KEY"
python -m examples.robot.eval libero \
  --model "$MODEL" --base-url "$BASE_URL" --api-key "$API_KEY" \
  --output data/robot/libero/eval
```

The demo picks an episode with `--suite`, `--task-id`, and `--init-state-id`; evaluation covers four suites of 10 tasks × 50 initial states — keep `--concurrency` within capacity.

### RoboDojo

```bash
python -m examples.robot.runtime_demo robodojo \
  --task-name classify_objects_by_language --layout-seed 0 --layout-index 0 \
  --model "$MODEL" --base-url "$BASE_URL" --api-key "$API_KEY"
python -m examples.robot.eval robodojo \
  --model "$MODEL" --base-url "$BASE_URL" --api-key "$API_KEY" \
  --output data/robot/robodojo/eval
```

The demo selects one stored layout. Evaluation discovers compatible tasks and layout seeds via `GET /episodes`, honors each task's native evaluation count and step limit (reserve layouts are not episodes), and reports unsupported tasks, saving them with the episode list in `config.json`. For parallel episodes, set `--max-sessions N` on the server and `--concurrency N` on the evaluator; extra work queues server-side.

Evaluation writes `config.json`, `episodes.jsonl`, and `traces/` under `--output` and resumes an existing directory automatically — stop the old evaluator first or pick a new directory. Model, prompts, control settings, compaction, and the RoboDojo catalog must match across runs; concurrency and URLs need not. Completed episodes (failures included) are skipped; errors and unfinished episodes restart from their initial state. Results append with one trace per attempt — use the latest per episode. An incomplete final record is dropped on resume; earlier results and traces are kept. `--compact-after-tokens` sets compaction in both commands (`0` disables it).

With recording enabled, RoboDojo results carry server-side log/video paths; videos finalize when each session closes. Action logs record starts, rejections, and results, without per-step traces. Each episode has its own log and video; episodes on the same worker share its worker log.

## Training (LIBERO)

Set paths and the server URL in `vime/prepare.sh` and `vime/train.sh`. Start Ray and a LIBERO server with `--max-sessions 8`, then:

```bash
bash examples/robot/vime/prepare.sh
bash examples/robot/vime/train.sh
```

## Control Contract

Each motion turn calls `execute_eef_target(target, steps, reason)` once:

- `target`: absolute pose(s) with `position` (meters), unit `quaternion_wxyz`, and boolean `gripper_closed`.
- `steps`: 1–5 control steps tracking the same target — not waypoints or wait-until-reached.
- `reason`: brief evidence and intent.

| Property | LIBERO | RoboDojo |
| --- | --- | --- |
| `target` | One pose | `left` and/or `right`; at least one arm |
| Control point / frame | `grip_site` in robot-base frame | `link6` in environment-origin frame, not either robot base |
| Control rate | 20 Hz | 25 Hz |
| RGB views | External and wrist | Head and both wrists |

Targets must stay within 0.05 m and 0.35 rad of the latest measured pose. Simulation pauses during inference; invalid actions cost one turn but no physical steps. RoboDojo arms share a step count; an omitted arm holds its measured pose at call start and keeps its gripper target. All targets are checked before either arm moves. Gripper-only actions still require the measured arm pose.

RoboDojo supplies task details, initial poses, step limit, and calibration at initialization and after compaction; per-turn observations add current EEF poses, finger joint positions, control steps, execution feedback, and RGB. Turns are unlimited unless `max_steps` is set, and the runtime enforces task termination and physical step limits. Success/termination flags stay internal. Compaction restores cached observations and calibration without resetting or replaying actions.
