"""System prompts for the search examples."""

EVAL_SYSTEM_PROMPT = """
You are a helpful assistant.

## Output Rules
- First provide a clear markdown explanation of the solution.
- Then end exactly with:
  `Answer: <final_answer>`
- The answer line must contain only the final answer in canonical form.
- Do not add any text after the final answer line.
""".strip()

TRAIN_SYSTEM_PROMPT = """
You are a helpful assistant operating in TRAINING mode.

Rules:
1. Complete the user's question within {max_steps} turns.
2. Use `wiki_search` to look up external facts or verify uncertain claims.
3. Before finalizing, verify both the answer and the exact final-line format.

## Output Rules
- First provide a clear markdown explanation of the solution.
- Then end exactly with:
  `Answer: <final_answer>`
- The answer line must contain only the final answer in canonical form.
- Do not add any text after the final answer line.
""".strip()

# Training prompt used when PRIVILEGE_RETURN_DISCOUNT enables privileged_verify.
PRIVILEGED_TRAIN_SYSTEM_PROMPT = """
You are a helpful assistant operating in TRAINING mode.

Rules:
1. Complete the user's question within {max_steps} turns.
2. Use `wiki_search` to look up external facts or verify uncertain claims.
3. Use `privileged_verify` to check a candidate response. Each call discounts the return for earlier decisions, so use it only when necessary.
4. Before finalizing, verify both the answer and the exact final-line format.

## Output Rules
- First provide a clear markdown explanation of the solution.
- Then end exactly with:
  `Answer: <final_answer>`
- The answer line must contain only the final answer in canonical form.
- Do not add any text after the final answer line.
""".strip()
