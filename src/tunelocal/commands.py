"""What each command does, step by step."""

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from tunelocal.backend import Model, load_model
from tunelocal.chat import chat
from tunelocal.compare import compare_answers
from tunelocal.config import CONFIG_FILE, Config, load_config
from tunelocal.data import Example, check_dataset, remove_duplicates
from tunelocal.errors import UserError
from tunelocal.evaluate import score_answers
from tunelocal.init import create_sample_project
from tunelocal.report import (
    print_comparison,
    print_report,
    print_scores,
    print_training,
    print_wrong_answers,
)
from tunelocal.runs import (
    TrainingRun,
    create_run_folder,
    find_latest_training_run,
    load_training_run,
    save_comparison,
    save_inputs,
    save_scores,
    save_training,
)
from tunelocal.split import Split, split_examples
from tunelocal.train import fine_tune


def run_init(args: argparse.Namespace) -> int:
    for path in create_sample_project(args.directory):
        print(f"Created {path}")
    print("\nOpen both files to see the examples and the settings.")
    return 0


def run_check(args: argparse.Namespace) -> int:
    report = check_dataset(args.data)
    print_report(report)
    return 1 if report.has_errors else 0


def run_baseline(args: argparse.Namespace) -> int:
    config = _read_config(args)
    split = _read_split(args.data)
    print(f"Loading {config.model}. The first time, this downloads it.")
    model = load_model(config.model)

    folder = create_run_folder(args.data.parent, "baseline")
    save_inputs(folder, config, split)
    _score_validation("Original model", model, config, split, folder)
    return 0


def run_train(args: argparse.Namespace) -> int:
    config = _read_config(args)
    overrides = {
        name: value
        for name in ("passes", "learning_rate", "batch_size", "save_memory")
        if (value := getattr(args, name)) is not None
    }
    config = replace(config, training=replace(config.training, **overrides))
    split = _read_split(args.data)

    folder = create_run_folder(args.data.parent, "train")
    save_inputs(folder, config, split)
    print(f"Training {config.model}. The first time, this downloads it.")
    result = fine_tune(config, split, folder)
    save_training(folder, result)
    print_training(result)

    model = load_model(config.model, result.adapter)
    _score_validation("Tuned model", model, config, split, folder)
    return 0


def run_compare(args: argparse.Namespace) -> int:
    run = _read_training_run(args)
    print(f"Comparing on {len(run.test)} test examples from {run.folder.name}")

    # One model at a time, so that only one is in memory.
    instructions = run.config.instructions
    print(f"\nOriginal model: {run.config.model}")
    original = _ask(load_model(run.config.model), instructions, run.test)
    print("\nTuned model: the same model with your adapter")
    tuned = _ask(load_model(run.config.model, run.adapter), instructions, run.test)
    comparison = compare_answers(score_answers(run.test, original), score_answers(run.test, tuned))

    folder = create_run_folder(run.folder.parent.parent, "compare")
    save_comparison(folder, run, comparison)
    print_comparison(comparison)
    print(f"\nSaved to {folder}")
    return 0


def run_chat(args: argparse.Namespace) -> int:
    run = _read_training_run(args)
    print(f"Loading the tuned model from {run.folder.name}")
    chat(load_model(run.config.model, run.adapter), run.config.instructions)
    return 0


def _read_training_run(args: argparse.Namespace) -> TrainingRun:
    return load_training_run(args.run_folder or find_latest_training_run(args.project))


def _read_config(args: argparse.Namespace) -> Config:
    config = load_config(args.config or args.data.parent / CONFIG_FILE)
    return replace(config, model=args.model) if args.model else config


def _read_split(data: Path) -> Split:
    report = check_dataset(data)
    if report.has_errors:
        raise UserError(f"{data} has errors. See them with: tunelocal check {data}")
    split = split_examples(remove_duplicates(report.examples))
    print(
        f"Split: {len(split.train)} training, {len(split.validation)} validation, "
        f"{len(split.test)} test (not used here)"
    )
    return split


def _score_validation(name: str, model: Model, config: Config, split: Split, folder: Path) -> None:
    texts = _ask(model, config.instructions, split.validation)
    scores, answers = score_answers(split.validation, texts)
    save_scores(folder, scores, answers)

    print(f"\n{name} on the validation examples")
    print_scores(scores)
    print_wrong_answers(answers)
    print(f"\nSaved to {folder}")


def _ask(model: Model, instructions: str, examples: Sequence[Example]) -> list[str]:
    texts = []
    for number, example in enumerate(examples, start=1):
        print(f"\rAnswering {number} of {len(examples)}", end="", flush=True)
        texts.append(model.answer(instructions, example.prompt))
    print()
    return texts
