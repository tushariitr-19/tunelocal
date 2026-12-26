"""What each command does, step by step."""

import argparse
from dataclasses import replace
from pathlib import Path

from tunelocal.backend import Model, load_model
from tunelocal.config import CONFIG_FILE, Config, load_config
from tunelocal.data import check_dataset, remove_duplicates
from tunelocal.errors import UserError
from tunelocal.evaluate import score_answers
from tunelocal.init import create_sample_project
from tunelocal.report import print_report, print_scores, print_training, print_wrong_answers
from tunelocal.runs import create_run_folder, save_inputs, save_scores, save_training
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
    texts = []
    for number, example in enumerate(split.validation, start=1):
        print(f"\rScoring {number} of {len(split.validation)}", end="", flush=True)
        texts.append(model.answer(config.instructions, example.prompt))
    scores, answers = score_answers(split.validation, texts)
    save_scores(folder, scores, answers)

    print(f"\n\n{name} on the validation examples")
    print_scores(scores)
    print_wrong_answers(answers)
    print(f"\nSaved to {folder}")
