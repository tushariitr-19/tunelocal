"""Score a model's answers against the expected ones."""

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from tunelocal.data import Example, parse_json

CODE_FENCE = re.compile(r"```(?:json)?\s*(.*?)\s*```", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Answer:
    example: Example
    text: str
    is_correct: bool


@dataclass(frozen=True)
class Scores:
    total: int
    exact: int
    # Only for data where every expected answer is a JSON object, otherwise None.
    valid_json: int | None
    fields: dict[str, int] | None


def score_answers(examples: Sequence[Example], texts: Sequence[str]) -> tuple[Scores, list[Answer]]:
    expected = [parse_json(example.completion) for example in examples]
    if not all(isinstance(value, dict) for value in expected):
        answers = [
            Answer(example, text, text.strip() == example.completion.strip())
            for example, text in zip(examples, texts, strict=True)
        ]
        exact = sum(answer.is_correct for answer in answers)
        return Scores(len(answers), exact, valid_json=None, fields=None), answers

    answers = []
    valid_json = 0
    fields: Counter[str] = Counter()
    for example, wanted, text in zip(examples, expected, texts, strict=True):
        got = _read_json_answer(text)
        fields.update({name: 0 for name in wanted})
        if isinstance(got, dict):
            valid_json += 1
            fields.update(name for name, value in wanted.items() if got.get(name) == value)
        answers.append(Answer(example, text, got == wanted))
    exact = sum(answer.is_correct for answer in answers)
    return Scores(len(answers), exact, valid_json, dict(fields)), answers


def _read_json_answer(text: str) -> Any:
    """Parse a JSON answer. A surrounding Markdown code fence is accepted from every model."""
    fenced = CODE_FENCE.fullmatch(text.strip())
    return parse_json(fenced.group(1) if fenced else text)
