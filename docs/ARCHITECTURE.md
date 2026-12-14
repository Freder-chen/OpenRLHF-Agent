# Architecture

## Components

```text
AgentRuntime -> Backend
            -> AgentSession -> Environment -> Tool
                            -> RewardPipeline (optional)
                            -> AgentRollout[]
```

| Component | Responsibility |
|---|---|
| `AgentRollout` | One context segment: initial messages plus action/observation snapshots. |
| `AgentSession` | Owns an environment task; executes actions, computes rewards, manages rollouts and compaction. |
| `AgentRuntime` | Drives a backend and session to run inference and stream messages. |
| `Environment` / `Tool` | Execute actions, supply current context and feedback, decide termination. |
| `RewardPipeline` | Optional process and final rewards. |

Dependency flows `openrlhf_agent.runtime` → `agentkit`, never the reverse. Sessions never call a model; rollouts only record data.

## Execution

- `session.reset(question=None)` resets the environment and opens a rollout with environment context plus optional task input.
- `session.step(action)` executes an `Action`, records its `Observation` (including any reward), and returns it.
- `runtime.run(messages=None)` starts a new task, then loops: generate an action, step the session, yield assistant and environment `Message` snapshots. `run_final()` returns the last assistant text.

`session.current_rollout.messages` is the live model context; `session.history` rebuilds the full task history as message dicts, with no repeated prefixes or generated summaries. `Environment.context_messages()` reads instructions and state without I/O or mutation — session uses it for reset and compaction. Callers serialize session operations and own backend/environment cleanup; errors propagate.

## Model interfaces

- `Backend.generate(messages, ...) -> (Action, context_tokens)` — shared by all three backends.
- `VLLMBackend.generate_tokens(...) -> GenerationResult` — native generation, exact token IDs and optional aligned logprobs.
- `CompletionProtocol` — renders prompts and incremental feedback, parses text into actions.

Runtime tracks per-run context counts, sessions own history, backends hold no conversation state. Every generation receives the current rollout's full context. `OpenAIResponsesBackend` pins `store=False` and replays `Message.response_output` without duplicating its normalized fields; chat backends use the normalized fields. `context_tokens` counts the latest generation's input plus output, excluding later environment feedback; `None` means unknown. Training can drive Session and CompletionProtocol directly, keeping sampled token IDs instead of re-tokenizing.

## Context compaction

`compact_after_tokens=None` disables it. Otherwise Runtime checks the latest context count after each completed step, before the next generation — not cumulative usage.

1. Session builds a summary request from the current context.
2. Runtime generates it with the same tools and `tool_choice="none"`.
3. `session.compact(summary)` opens a new rollout as **environment context → task input → summary**.

Compaction preserves task history, environment state, and the global step count. Invalid summaries raise without replacing the old rollout. Manual stepping generates no summaries.
