import pytest

from tunelocal.data import Example
from tunelocal.evaluate import Scores, score_answers

RIGHT = '{"list": "home", "priority": "high"}'


def score(expected: str, *answers: str) -> Scores:
    examples = [Example(line, "note", expected) for line in range(1, len(answers) + 1)]
    return score_answers(examples, answers)[0]


def test_json_answers_are_scored_per_field() -> None:
    scores = score(
        RIGHT,
        '{"priority":"high","list":"home"}',
        '{"list": "home", "priority": "low"}',
        "home, high",
    )

    assert scores == Scores(total=3, exact=1, valid_json=2, fields={"list": 2, "priority": 1})


@pytest.mark.parametrize("answer", [f"```json\n{RIGHT}\n```", f"```\n{RIGHT}\n```", f" {RIGHT}\n"])
def test_code_fences_and_spacing_are_accepted(answer: str) -> None:
    assert score(RIGHT, answer).exact == 1


@pytest.mark.parametrize("answer", [f"Sure! {RIGHT}", '["home", "high"]', ""])
def test_anything_else_around_the_json_is_not_valid(answer: str) -> None:
    scores = score(RIGHT, answer)

    assert (scores.valid_json, scores.exact) == (0, 0)


def test_extra_fields_are_not_an_exact_match() -> None:
    scores = score(RIGHT, '{"list": "home", "priority": "high", "why": "leak"}')

    assert scores == Scores(total=1, exact=0, valid_json=1, fields={"list": 1, "priority": 1})


def test_plain_text_is_scored_by_exact_match_only() -> None:
    assert score("yes", "yes\n", "Yes") == Scores(total=2, exact=1, valid_json=None, fields=None)
