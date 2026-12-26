"""Divide examples into training, validation and test sets."""

import random
import re
from collections.abc import Sequence
from dataclasses import dataclass

from tunelocal.data import Example
from tunelocal.errors import UserError

# Fixed, so the same data always gives the same split.
SEED = 0
TRAIN_SHARE, VALIDATION_SHARE, TEST_SHARE = 0.6, 0.2, 0.2
MIN_EXAMPLES = 10

# Prompts sharing at least this share of their words count as near-identical.
SIMILARITY = 0.6


@dataclass(frozen=True)
class Split:
    train: list[Example]
    validation: list[Example]
    test: list[Example]


def split_examples(examples: Sequence[Example]) -> Split:
    """Split at random, keeping near-identical prompts together so the test set is not leaked.

    Expects examples without duplicates.
    """
    if len(examples) < MIN_EXAMPLES:
        raise UserError(
            f"Only {len(examples)} different examples, but at least {MIN_EXAMPLES} are needed.\n"
            "Add more examples and try again."
        )

    groups = _group_similar(examples)
    random.Random(SEED).shuffle(groups)
    groups.sort(key=len, reverse=True)

    parts: list[list[Example]] = [[], [], []]
    targets = [share * len(examples) for share in (TRAIN_SHARE, VALIDATION_SHARE, TEST_SHARE)]
    for group in groups:
        # Fill whichever part is furthest from its target size.
        missing = [target - len(part) for target, part in zip(targets, parts, strict=True)]
        parts[missing.index(max(missing))].extend(group)

    if not all(parts):
        raise UserError(
            "The examples are too similar to each other to set some aside for testing.\n"
            "Add examples with more varied prompts."
        )
    train, validation, test = (sorted(part, key=lambda example: example.line) for part in parts)
    return Split(train, validation, test)


def _group_similar(examples: Sequence[Example]) -> list[list[Example]]:
    words = [set(re.findall(r"\w+", example.prompt.casefold())) for example in examples]
    parents = list(range(len(examples)))

    def find_root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = parents[index]
        return index

    for second in range(len(examples)):
        for first in range(second):
            if _are_similar(words[first], words[second]):
                parents[find_root(second)] = find_root(first)

    groups: dict[int, list[Example]] = {}
    for index, example in enumerate(examples):
        groups.setdefault(find_root(index), []).append(example)
    return list(groups.values())


def _are_similar(first: set[str], second: set[str]) -> bool:
    smaller, larger = sorted((len(first), len(second)))
    if smaller < SIMILARITY * larger:
        return False
    return len(first & second) >= SIMILARITY * len(first | second)
