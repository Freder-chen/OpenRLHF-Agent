"""Result rewards that score the final answer against a label."""

from __future__ import annotations

import json
import logging
import re
import string
from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from openai import AsyncOpenAI

from openrlhf_agent.agentkit.rewards.math import answers_match
from openrlhf_agent.types import Action, Message

logger = logging.getLogger(__name__)

CRITIC_PROMPT_TEMPLATE = """
Act as an impartial evaluator to determine whether an AI assistant’s response is consistent with—or exceeds—the quality of a provided reference answer to a given question.
Consider the following factors: helpfulness, relevance, accuracy, depth, creativity, harmlessness, and overall quality. Analyze these dimensions based on the specific problem, as different tasks may emphasize different criteria.
Avoid biases related to the position of responses, response length, or assistant names. Be objective in your assessment.
Output your judgment strictly as: [[Yes]] if the assistant’s response is consistent with or better than the reference answer, [[No]] otherwise.

[User Question]
{question}

[The Start of Reference Answer]
{label}
[The End of Reference Answer]

[The Start of Assistant's Response]
{response}
[The End of Assistant's Response]
""".strip()


def require_label(label: Any) -> Any:
    """Return the label, or raise when a trajectory has none to score."""

    if label is None:
        raise ValueError("label is required to score a response")
    return label


def as_label_list(label: Any) -> list[Any]:
    """Normalize a string label or label sequence into a list."""

    labels = [label] if isinstance(label, str) else label
    if not isinstance(labels, list):
        raise TypeError(f"label must be a string or list, got {type(label).__name__}")
    return labels


def extract_final_answer(response: str) -> str | None:
    """Return the text after the last `Answer:` line, if any."""

    matches = re.findall(r"(?im)^\s*Answer:\s*(.+?)\s*$", response)
    if not matches:
        return None
    return matches[-1].strip() or None


def normalize_answer(text: str) -> str:
    """Lowercase and drop punctuation and articles, as Search-R1 does."""

    text = text.lower().translate(str.maketrans("", "", string.punctuation))
    return " ".join(re.sub(r"\b(a|an|the)\b", " ", text).split())


class ResultReward(ABC):
    """Scores the final user-visible reply."""

    @abstractmethod
    async def score(
        self,
        *,
        action: Action,
        label: Any,
        question: Sequence[Message] = (),
    ) -> float:
        """Return the reward for the assistant's final answer."""

    def extract_final_response(self, action: Action) -> str | None:
        """Return the final plain-text answer, or None while the model still calls tools."""

        if action.tool_calls or not action.content:
            return None
        return action.content.strip()


@dataclass
class MatchingReward(ResultReward):
    """Compare the final plain-text answer with the label."""

    correct_score: float = 1.0
    format_score: float = 0.1
    miss_score: float = 0.0

    def score_response(self, response: str, label: Any) -> float:
        """Score a plain-text response against the target label."""

        label = str(require_label(label)).strip()
        return self.correct_score if response.strip() == label else self.format_score

    async def score(
        self,
        *,
        action: Action,
        label: Any,
        question: Sequence[Message] = (),
    ) -> float:
        response = self.extract_final_response(action)
        if not response:
            return self.miss_score
        return self.score_response(response, label)


class MathMatchingReward(MatchingReward):
    """Matching reward that also checks symbolic math equivalence for boxed LaTeX answers."""

    def score_response(self, response: str, label: Any) -> float:
        for gold in as_label_list(require_label(label)):
            if answers_match(response, gold):
                return self.correct_score
        return self.format_score


class SearchMatchingReward(MatchingReward):
    """Exact-match reward for Search-R1 style QA.

    Extract the `Answer:` line, normalize it, and match it against any label.
    """

    def score_response(self, response: str, label: Any) -> float:
        labels = as_label_list(require_label(label))

        prediction = extract_final_answer(response)
        if prediction is None:
            return self.miss_score

        normalized_labels = {normalize_answer(str(item)) for item in labels}
        if normalize_answer(prediction) in normalized_labels:
            return self.correct_score
        return self.format_score


@dataclass
class GRMJudgeReward(ResultReward):
    """Reward scored by querying an external GRM-compatible endpoint."""

    model: str
    api_key: str
    base_url: str | None = None

    prompt_template: str = CRITIC_PROMPT_TEMPLATE

    correct_score: float = 1.0
    incorrect_score: float = 0.0
    unknown_score: float = 0.5

    def __post_init__(self) -> None:
        self.client = AsyncOpenAI(
            base_url=self.base_url,
            api_key=self.api_key,
        )

    async def score(
        self,
        *,
        action: Action,
        label: Any,
        question: Sequence[Message] = (),
    ) -> float:
        """Request the external evaluator to score the final answer."""

        label = require_label(label)

        response = self.extract_final_response(action)
        if not response:
            return self.incorrect_score

        question_parts = []
        for message in question:
            if message.content is not None and not isinstance(message.content, str):
                raise TypeError("GRMJudgeReward only supports text messages")
            lines = [f"[{message.role.capitalize()}]", message.content or ""]
            for call in message.tool_calls or []:
                arguments = json.dumps(call.arguments or {}, ensure_ascii=False)
                lines.append(f"Tool call: {call.name}({arguments})")
            question_parts.append("\n".join(lines))

        prompt = self.prompt_template.format(
            question="\n\n".join(question_parts),
            label=label,
            response=response,
        )
        try:
            reply = await self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as error:
            logger.warning("GRM judge request failed: %s", error)
            return self.unknown_score

        if not reply.choices or not reply.choices[0].message.content:
            return self.unknown_score

        verdicts = re.findall(r"\[\[(Yes|No)\]\]", reply.choices[0].message.content, re.IGNORECASE)
        if not verdicts:
            return self.unknown_score
        return (
            self.correct_score
            if verdicts[-1].lower() == "yes"
            else self.incorrect_score
        )
