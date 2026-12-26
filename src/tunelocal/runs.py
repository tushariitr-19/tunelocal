"""Save each run in its own folder, so nothing is ever overwritten."""

import json
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from tunelocal.backend import ADAPTER_FILE
from tunelocal.compare import AnswerPair, Comparison
from tunelocal.config import Config, Training
from tunelocal.data import Example
from tunelocal.errors import UserError
from tunelocal.evaluate import Answer, Scores
from tunelocal.split import Split
from tunelocal.train import TrainingResult


@dataclass(frozen=True)
class TrainingRun:
    folder: Path
    config: Config
    test: list[Example]
    adapter: Path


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


def save_comparison(folder: Path, run: TrainingRun, comparison: Comparison) -> None:
    summary = {
        "training_run": run.folder.name,
        "model": run.config.model,
        "verdict": comparison.verdict,
        "fixed": len(comparison.fixed),
        "broken": len(comparison.broken),
        "still_wrong": len(comparison.still_wrong),
        "original": asdict(comparison.original),
        "tuned": asdict(comparison.tuned),
    }
    _write_json(folder / "comparison.json", summary)
    _write_jsonl(folder / "answers.jsonl", (_pair_record(pair) for pair in comparison.pairs))


def find_latest_training_run(project: Path) -> Path:
    """The newest finished training run. Its name starts with the time it was created."""
    finished = [path.parent for path in project.glob("runs/train-*/training.json")]
    if not finished:
        raise UserError(
            f"No finished training run in {project}.\n"
            "Give the folder that holds your data, or train first with: tunelocal train data.jsonl"
        )
    return max(finished, key=lambda folder: folder.name)


def load_training_run(folder: Path) -> TrainingRun:
    adapter = folder / "adapter"
    try:
        settings = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        config = Config(**{**settings, "training": Training(**settings["training"])})
        lines = (folder / "split" / "test.jsonl").read_text(encoding="utf-8").split("\n")
        test = [Example(**json.loads(line)) for line in lines if line]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise UserError(f"{folder} is not a complete training run.\nTrain again.") from error
    if not (adapter / ADAPTER_FILE).is_file():
        raise UserError(f"{folder} has no trained adapter.\nTrain again.")
    return TrainingRun(folder, config, test, adapter)


def _answer_record(answer: Answer) -> dict[str, Any]:
    example: Example = answer.example
    return {
        "line": example.line,
        "prompt": example.prompt,
        "expected": example.completion,
        "answer": answer.text,
        "correct": answer.is_correct,
    }


def _pair_record(pair: AnswerPair) -> dict[str, Any]:
    example = pair.original.example
    return {
        "line": example.line,
        "prompt": example.prompt,
        "expected": example.completion,
        "original": pair.original.text,
        "original_correct": pair.original.is_correct,
        "tuned": pair.tuned.text,
        "tuned_correct": pair.tuned.is_correct,
    }


def _write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(exist_ok=True)
    lines = (json.dumps(record, ensure_ascii=False) + "\n" for record in records)
    path.write_text("".join(lines), encoding="utf-8")
