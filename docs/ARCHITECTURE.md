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
| `AgentRollout` | Records one context segment: initial messages and action/observation snapshots. |
| `AgentSession` | Owns an environment task, executes actions, computes rewards, and manages rollouts and compaction. |
| `AgentRuntime` | Combines a backend and session to run inference and stream messages. |
| `Environment` / `Tool` | Execute actions, provide current context and feedback, and determine termination. |
| `RewardPipeline` | Computes optional process and final rewards. |

`openrlhf_agent.runtime` depends on `agentkit`, not the reverse. Session does not call a model; Rollout only records data.

## Execution

- `session.reset(question=None)` resets the environment and starts a rollout with environment context and optional task input.
- `session.step(action)` executes an `Action`, records its `Observation`, and returns `(observation, reward)`.
- `runtime.run(messages=None)` always starts a new task, then repeats: generate an action, step the session, yield assistant and environment `Message` snapshots. `run_final()` returns the last assistant text.

`session.current_rollout.messages` is the active model context. `session.history.messages` reconstructs the full task history without repeated prefixes or generated summaries.

`Environment.context_messages()` reads current instructions and state without I/O or mutation. Session uses it for reset and compaction.

Callers serialize session operations and own backend/environment cleanup. Errors propagate to the caller.

## Model interfaces

- `Backend.generate(messages, ...) -> (Action, context_tokens)`: shared by `OpenAIChatBackend`, `OpenAIResponsesBackend`, and `VLLMBackend`.
- `VLLMBackend.generate_tokens(...) -> GenerationResult`: native generation preserving exact token IDs and optional aligned logprobs.
- `CompletionProtocol`: renders prompts and incremental feedback, and parses generated text into actions.

Runtime keeps response IDs and context counts per run; backends do not own conversation state. `context_tokens` counts the latest generation's input plus output, excluding subsequent environment feedback. `None` means unknown.

Training can drive Session and CompletionProtocol directly, retaining sampled token IDs instead of re-tokenizing generated text.

## Context compaction

`compact_after_tokens=None` disables automatic compaction. For active tasks, Runtime checks the latest known context count after a completed step and before the next generation; it is not cumulative usage.

1. Session builds a summary request from the current context.
2. Runtime generates text with the same tools, `tool_choice="none"`, and no response chain.
3. `session.compact(summary)` starts a new rollout with **environment context → task input → summary**. Runtime clears its response chain.

Compaction preserves task history, environment state, and the global step count. Invalid summaries raise an error without replacing the old rollout. Manual stepping does not generate summaries.
