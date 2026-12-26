"""Command-line entry point. Parses arguments and hands off to the other modules."""

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from tunelocal import __version__
from tunelocal.backend import load_model
from tunelocal.config import CONFIG_FILE, load_config
from tunelocal.data import check_dataset, remove_duplicates
from tunelocal.errors import UserError
from tunelocal.evaluate import score_answers
from tunelocal.init import create_sample_project
from tunelocal.report import print_report, print_scores, print_wrong_answers
from tunelocal.runs import create_run_folder, save_inputs, save_scores
from tunelocal.split import split_examples


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tunelocal",
        description=(
            "Fine-tune a small LLM on your own examples, locally on your Mac, "
            "and see if it actually improved."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    commands = parser.add_subparsers(title="commands", metavar="<command>")

    init = commands.add_parser(
        "init",
        help="create a sample dataset and config",
        description="Create a sample dataset and config. Existing files are never overwritten.",
    )
    init.add_argument(
        "directory",
        nargs="?",
        type=Path,
        default=Path("."),
        help="where to create the files (default: the current folder)",
    )
    init.set_defaults(run=run_init)

    check = commands.add_parser(
        "check",
        help="find problems in a dataset before training",
        description="Find problems in a dataset and explain how to fix them. Changes nothing.",
    )
    check.add_argument("data", type=Path, help="the dataset, a .jsonl file")
    check.set_defaults(run=run_check)

    baseline = commands.add_parser(
        "baseline",
        help="score the original model, to see if fine-tuning is worth it",
        description=(
            "Score the original model on validation examples. "
            "The test examples are set aside for the final comparison."
        ),
    )
    baseline.add_argument("data", type=Path, help="the dataset, a .jsonl file")
    baseline.add_argument(
        "--config", type=Path, help=f"the settings file (default: {CONFIG_FILE} next to the data)"
    )
    baseline.add_argument("--model", help="use this model instead of the one in the settings file")
    baseline.set_defaults(run=run_baseline)
    return parser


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
    config = load_config(args.config or args.data.parent / CONFIG_FILE)
    if args.model:
        config = replace(config, model=args.model)

    report = check_dataset(args.data)
    if report.has_errors:
        raise UserError(f"{args.data} has errors. See them with: tunelocal check {args.data}")
    split = split_examples(remove_duplicates(report.examples))
    print(
        f"Split: {len(split.train)} training, {len(split.validation)} validation, "
        f"{len(split.test)} test (not used here)"
    )

    print(f"Loading {config.model}. The first time, this downloads it.")
    model = load_model(config.model)
    folder = create_run_folder(args.data.parent, "baseline")
    save_inputs(folder, config, split)

    texts = []
    for number, example in enumerate(split.validation, start=1):
        print(f"\rScoring {number} of {len(split.validation)}", end="", flush=True)
        texts.append(model.answer(config.instructions, example.prompt))
    scores, answers = score_answers(split.validation, texts)
    save_scores(folder, scores, answers)

    print("\n\nOriginal model on the validation examples")
    print_scores(scores)
    print_wrong_answers(answers)
    print(f"\nSaved to {folder}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if "run" not in args:
        parser.print_help()
        return 0
    try:
        exit_code: int = args.run(args)
    except UserError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("\nStopped.", file=sys.stderr)
        return 130
    return exit_code
