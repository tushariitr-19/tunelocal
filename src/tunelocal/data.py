"""Read a JSONL dataset and find problems in it before training."""

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from tunelocal.errors import UserError

FIELDS = ("prompt", "completion")
EXPECTED_LINE = '{"prompt": "...", "completion": "..."}'

# Rules of thumb. They only trigger warnings, never errors.
RECOMMENDED_EXAMPLES = 100
MAX_TOKENS = 2048
CHARACTERS_PER_TOKEN = 4
IMBALANCE_RATIO = 5
MAX_LABELS = 20
MIN_EXAMPLES_PER_LABEL = 5

MAX_LINES_SHOWN = 10


@dataclass(frozen=True)
class Example:
    line: int
    prompt: str
    completion: str


@dataclass(frozen=True)
class Problem:
    severity: Literal["error", "warning"]
    message: str
    fix: str


@dataclass(frozen=True)
class Report:
    examples: list[Example]
    problems: list[Problem]

    @property
    def has_errors(self) -> bool:
        return any(problem.severity == "error" for problem in self.problems)


def check_dataset(path: Path) -> Report:
    """Read the dataset at path and report every problem found in it."""
    examples, problems = _parse(_read_text(path))
    problems += _find_conflicts(examples)
    problems += _find_duplicates(examples)
    problems += _find_long_examples(examples)
    problems += _find_imbalance(examples)
    if 0 < len(examples) < RECOMMENDED_EXAMPLES:
        problems.append(
            Problem(
                "warning",
                f"Only {len(examples)} usable {_plural(len(examples), 'example')}",
                f"Aim for at least {RECOMMENDED_EXAMPLES}. With fewer, the model learns less "
                "and the scores are less reliable.",
            )
        )
    return Report(examples, problems)


def remove_duplicates(examples: Iterable[Example]) -> list[Example]:
    """Keep the first of each set of identical examples."""
    unique: dict[tuple[str, str], Example] = {}
    for example in examples:
        unique.setdefault(_identity(example), example)
    return list(unique.values())


def parse_json(text: str) -> Any:
    """Return the parsed value, or None if the text is not valid JSON."""
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _read_text(path: Path) -> str:
    try:
        text = path.read_text(encoding="utf-8-sig")
    except FileNotFoundError as error:
        raise UserError(
            f"{path} does not exist.\nCheck the path, or run: tunelocal init my-project"
        ) from error
    except UnicodeDecodeError as error:
        raise UserError(
            f"{path} is not a UTF-8 text file.\nSave it as UTF-8 and try again."
        ) from error
    except OSError as error:
        raise UserError(f"Could not read {path}: {error.strerror}.") from error

    if not text.strip():
        raise UserError(f"{path} is empty.\nAdd one example per line: {EXPECTED_LINE}")
    if text.lstrip().startswith("["):
        raise UserError(
            f"{path} looks like a JSON list, but one example per line is needed.\n"
            f"Remove the surrounding [ ] and the commas between examples: {EXPECTED_LINE}"
        )
    return text


def _parse(text: str) -> tuple[list[Example], list[Problem]]:
    examples: list[Example] = []
    invalid_json: list[int] = []
    not_objects: list[int] = []
    missing: dict[str, list[int]] = defaultdict(list)
    not_text: dict[str, list[int]] = defaultdict(list)
    empty: dict[str, list[int]] = defaultdict(list)

    # Not splitlines(): it also splits on characters that are allowed inside JSON text.
    for number, line in enumerate(text.split("\n"), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError:
            invalid_json.append(number)
            continue
        if not isinstance(record, dict):
            not_objects.append(number)
            continue

        usable = True
        for field in FIELDS:
            if field not in record:
                missing[field].append(number)
            elif not isinstance(record[field], str):
                not_text[field].append(number)
            elif not record[field].strip():
                empty[field].append(number)
            else:
                continue
            usable = False
        if usable:
            examples.append(Example(number, record["prompt"], record["completion"]))

    problems: list[Problem] = []
    if invalid_json:
        problems.append(
            Problem(
                "error",
                f"Invalid JSON on {_lines(invalid_json)}",
                f"Each line must look like {EXPECTED_LINE}. Common causes are single quotes, "
                'a missing comma, or a quote inside the text that is not written as \\".',
            )
        )
    if not_objects:
        problems.append(
            Problem(
                "error",
                f"Not a JSON object on {_lines(not_objects)}",
                f"Each line must look like {EXPECTED_LINE}.",
            )
        )
    for field in FIELDS:
        if missing[field]:
            problems.append(
                Problem(
                    "error",
                    f'"{field}" is missing on {_lines(missing[field])}',
                    f'Add "{field}" to each line, and check its spelling.',
                )
            )
        if not_text[field]:
            problems.append(
                Problem(
                    "error",
                    f'"{field}" is not text on {_lines(not_text[field])}',
                    "Put the value in quotes. JSON inside it needs escaped quotes, "
                    'like "{\\"list\\": \\"home\\"}".',
                )
            )
        if empty[field]:
            problems.append(
                Problem(
                    "error",
                    f'"{field}" is empty on {_lines(empty[field])}',
                    "Fill it in or delete the line.",
                )
            )
    return examples, problems


def _find_conflicts(examples: Iterable[Example]) -> list[Problem]:
    by_prompt: dict[str, list[Example]] = defaultdict(list)
    for example in examples:
        by_prompt[_normalize(example.prompt)].append(example)

    conflicts = [
        [example.line for example in group]
        for group in by_prompt.values()
        if len({_normalize_completion(example.completion) for example in group}) > 1
    ]
    if not conflicts:
        return []
    return [
        Problem(
            "error",
            f"{len(conflicts)} {_plural(len(conflicts), 'prompt')} with different answers: "
            + "; ".join(_lines(lines) for lines in conflicts[:MAX_LINES_SHOWN])
            + _and_more(len(conflicts)),
            "Keep one answer for each prompt. Contradictions confuse the model.",
        )
    ]


def _find_duplicates(examples: Sequence[Example]) -> list[Problem]:
    kept = {example.line for example in remove_duplicates(examples)}
    repeats = [example.line for example in examples if example.line not in kept]
    if not repeats:
        return []
    return [
        Problem(
            "warning",
            f"Repeats of an earlier example on {_lines(repeats)}",
            "Delete the repeats. They add nothing new to learn from.",
        )
    ]


def _find_long_examples(examples: Iterable[Example]) -> list[Problem]:
    limit = MAX_TOKENS * CHARACTERS_PER_TOKEN
    long = [
        example.line
        for example in examples
        if len(example.prompt) + len(example.completion) > limit
    ]
    if not long:
        return []
    return [
        Problem(
            "warning",
            f"Very long text on {_lines(long)}",
            f"Shorten to under about {limit:,} characters. This is an estimate of the "
            f"{MAX_TOKENS:,}-token training limit. Anything past the limit is cut off.",
        )
    ]


def _find_imbalance(examples: Iterable[Example]) -> list[Problem]:
    problems = []
    for name, counts in _count_labels(examples).items():
        looks_like_labels = (
            1 < len(counts) <= MAX_LABELS and counts.total() >= len(counts) * MIN_EXAMPLES_PER_LABEL
        )
        if not looks_like_labels:
            continue
        ranked = counts.most_common()
        (common, common_count), (rare, rare_count) = ranked[0], ranked[-1]
        if common_count >= rare_count * IMBALANCE_RATIO:
            problems.append(
                Problem(
                    "warning",
                    f"Uneven {name}: {common} appears {common_count} times, "
                    f"but {rare} only {rare_count}",
                    f"Add more examples of {rare}, or the model may rarely choose it.",
                )
            )
    return problems


def _count_labels(examples: Iterable[Example]) -> dict[str, Counter[str]]:
    """Count the values of each JSON field, or whole answers when they are not JSON objects."""
    counts: dict[str, Counter[str]] = defaultdict(Counter)
    for example in examples:
        answer = parse_json(example.completion)
        if isinstance(answer, dict):
            for field, value in answer.items():
                counts[f'"{field}" values'][json.dumps(value, ensure_ascii=False)] += 1
        else:
            counts["answers"][json.dumps(example.completion.strip(), ensure_ascii=False)] += 1
    return counts


def _identity(example: Example) -> tuple[str, str]:
    return _normalize(example.prompt), _normalize_completion(example.completion)


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _normalize_completion(completion: str) -> str:
    """Make JSON answers that differ only in spacing or key order compare as equal."""
    answer = parse_json(completion)
    return _normalize(completion) if answer is None else json.dumps(answer, sort_keys=True)


def _plural(count: int, word: str) -> str:
    return word if count == 1 else f"{word}s"


def _and_more(count: int) -> str:
    hidden = count - MAX_LINES_SHOWN
    return f" and {hidden} more" if hidden > 0 else ""


def _lines(numbers: Sequence[int]) -> str:
    shown = ", ".join(str(number) for number in numbers[:MAX_LINES_SHOWN])
    return f"{_plural(len(numbers), 'line')} {shown}{_and_more(len(numbers))}"
