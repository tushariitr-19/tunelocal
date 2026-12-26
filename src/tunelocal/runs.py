"""Save each run in its own folder, so nothing is ever overwritten."""

import json
from collections.abc import Iterable
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Any

from tunelocal.config import Config
from tunelocal.data import Example
from tunelocal.errors import UserError
from tunelocal.evaluate import Answer, Scores
from tunelocal.split import Split
from tunelocal.train import TrainingResult


def create_run_folder(parent: Path, kind: str) -> Path:
    folder = parent / "runs" / f"{kind}-{datetime.now():%Y%m%d-%H%M%S}"
    try:
        folder.mkdir(parents=True)
    except OSError as error:
        raise UserError(f"Could not create {folder}: {error.strerror}.") from error
    return folder


def save_inputs(folder: Path, config: Config, split: Split) -> None:
    """Record the settings and the exact examples used."""
    _write_json(folder / "config.json", asdict(config))
    for name, examples in asdict(split).items():
        _write_jsonl(folder / "split" / f"{name}.jsonl", examples)


def save_training(folder: Path, result: TrainingResult) -> None:
    log = asdict(result.log)
    _write_json(folder / "training.json", {"kept_step": result.kept_step, **log})


def save_scores(folder: Path, scores: Scores, answers: Iterable[Answer]) -> None:
    _write_json(folder / "scores.json", asdict(scores))
    _write_jsonl(folder / "answers.jsonl", (_answer_record(answer) for answer in answers))


def _answer_record(answer: Answer) -> dict[str, Any]:
    example: Example = answer.example
    return {
        "line": example.line,
        "prompt": example.prompt,
        "expected": example.completion,
        "answer": answer.text,
        "correct": answer.is_correct,
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(exist_ok=True)
    lines = (json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text("".join(lines), encoding="utf-8")
