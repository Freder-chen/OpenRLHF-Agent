"""Run one search-agent question with Qwen2.5."""

import asyncio

from openrlhf_agent.agentkit import AgentSession
from openrlhf_agent.runtime import AgentRuntime
from openrlhf_agent.agentkit.environments import FunctionCallEnvironment
from openrlhf_agent.agentkit.tools import WikiSearchTool
from openrlhf_agent.model import Qwen2p5Protocol, VLLMBackend


SYSTEM_PROMPT = """
You are a helpful assistant.

## Output Rules
- First provide a clear markdown explanation of the solution.
- Then end exactly with:
  `Answer: <final_answer>`
- The answer line must contain only the final answer in canonical form.
- Do not add any text after the final answer line.
""".strip()


async def main() -> None:
    agent_runtime = AgentRuntime(
        backend=VLLMBackend(
            model="qwen2.5",
            base_url="http://127.0.0.1:8009",
            api_key="empty",
            protocol=Qwen2p5Protocol(),
        ),
        session=AgentSession(
            environment=FunctionCallEnvironment(
                system_prompt=SYSTEM_PROMPT,
                tools=[WikiSearchTool(base_url="http://127.0.0.1:8000/retrieve")],
            ),
        ),
    )
    messages = [
        {
            "role": "user",
            "content": "What did the technical device made by the British aeronautical engineer during the Second World War do?",
        }
    ]
    async for message in agent_runtime.run(messages):
        print(message)


if __name__ == "__main__":
    asyncio.run(main())
