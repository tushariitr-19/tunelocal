"""Keep the sample dataset and config consistent with the labeling rules."""

import json
import tomllib
from collections import Counter
from importlib.resources import files

SAMPLE = files("tunelocal") / "sample"
LISTS = {"shopping", "home", "health", "admin", "people"}
PRIORITIES = {"high", "medium", "low"}


def load_examples() -> list[dict[str, str]]:
    lines = (SAMPLE / "data.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def test_every_example_has_a_note_and_allowed_labels() -> None:
    for example in load_examples():
        assert example.keys() == {"prompt", "completion"}
        assert example["prompt"].strip()
        labels = json.loads(example["completion"])
        assert labels.keys() == {"list", "priority"}
        assert labels["list"] in LISTS
        assert labels["priority"] in PRIORITIES


def test_notes_are_unique() -> None:
    counts = Counter(example["prompt"].casefold() for example in load_examples())
    assert [prompt for prompt, count in counts.items() if count > 1] == []


def test_every_combination_of_labels_is_equally_common() -> None:
    counts = Counter(example["completion"] for example in load_examples())
    assert len(counts) == len(LISTS) * len(PRIORITIES)
    assert len(set(counts.values())) == 1


def test_config_explains_every_label() -> None:
    config = tomllib.loads((SAMPLE / "tunelocal.toml").read_text(encoding="utf-8"))
    assert config["model"]
    for label in LISTS | PRIORITIES:
        assert f"- {label}:" in config["instructions"]
