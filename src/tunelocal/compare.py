"""Compare the original and the tuned model on the same examples."""

from collections.abc import Sequence
from dataclasses import dataclass
from math import comb
from typing import Literal

from tunelocal.evaluate import Answer, Scores

# A difference this unlikely to be chance counts as real.
SIGNIFICANCE = 0.05

Verdict = Literal["better", "worse", "unclear"]


@dataclass(frozen=True)
class AnswerPair:
    original: Answer
    tuned: Answer


@dataclass(frozen=True)
class Comparison:
    original: Scores
    tuned: Scores
    pairs: list[AnswerPair]

    @property
    def fixed(self) -> list[AnswerPair]:
        return [p for p in self.pairs if p.tuned.is_correct and not p.original.is_correct]

    @property
    def broken(self) -> list[AnswerPair]:
        return [p for p in self.pairs if p.original.is_correct and not p.tuned.is_correct]

    @property
    def still_wrong(self) -> list[AnswerPair]:
        return [p for p in self.pairs if not p.original.is_correct and not p.tuned.is_correct]

    @property
    def verdict(self) -> Verdict:
        fixed, broken = len(self.fixed), len(self.broken)
        if chance_of_luck(fixed, broken) >= SIGNIFICANCE:
            return "unclear"
        return "better" if fixed > broken else "worse"


def compare_answers(
    original: tuple[Scores, Sequence[Answer]], tuned: tuple[Scores, Sequence[Answer]]
) -> Comparison:
    pairs = [AnswerPair(*answers) for answers in zip(original[1], tuned[1], strict=True)]
    return Comparison(original[0], tuned[0], pairs)


def chance_of_luck(fixed: int, broken: int) -> float:
    """How likely a split at least this uneven is if both models were equally good.

    This is the exact McNemar test: only answers where the models differ count, and
    each is treated as a coin flip.
    """
    changed = fixed + broken
    one_side = sum(comb(changed, count) for count in range(min(fixed, broken) + 1))
    return min(1.0, 2 * one_side / 2**changed)
