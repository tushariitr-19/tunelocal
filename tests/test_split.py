from importlib.resources import files
from pathlib import Path

import pytest

from tunelocal.data import Example, check_dataset, remove_duplicates
from tunelocal.errors import UserError
from tunelocal.split import split_examples


def examples(*prompts: str) -> list[Example]:
    return [Example(line, prompt, "x") for line, prompt in enumerate(prompts, start=1)]


def test_sample_data_is_split_60_20_20_without_overlap() -> None:
    data = check_dataset(Path(str(files("tunelocal") / "sample" / "data.jsonl"))).examples

    split = split_examples(data)

    assert [len(split.train), len(split.validation), len(split.test)] == [288, 96, 96]
    together = split.train + split.validation + split.test
    assert sorted(together, key=lambda example: example.line) == data


def test_split_is_the_same_every_time() -> None:
    data = examples(*(f"word{i}" for i in range(50)))

    assert split_examples(data) == split_examples(data)


def test_near_identical_prompts_stay_together() -> None:
    unique = [f"word{i}" for i in range(30)]
    pairs = [f"please water plant{i} in the garden {day}" for i in range(10) for day in ("a", "b")]

    split = split_examples(examples(*unique, *pairs))

    for part in (split.train, split.validation, split.test):
        plants = [e.prompt.split()[2] for e in part if e.prompt.startswith("please")]
        assert all(plants.count(plant) == 2 for plant in plants)


def test_too_few_examples_is_explained() -> None:
    with pytest.raises(UserError, match="Only 9 different examples"):
        split_examples(examples(*(f"word{i}" for i in range(9))))


def test_examples_that_are_all_alike_are_explained() -> None:
    with pytest.raises(UserError, match="too similar"):
        split_examples(examples(*(f"please buy one more item number {i}" for i in range(20))))


def test_remove_duplicates_keeps_the_first() -> None:
    kept = remove_duplicates(examples("buy milk", "call mum", "buy  milk "))

    assert [example.line for example in kept] == [1, 2]
