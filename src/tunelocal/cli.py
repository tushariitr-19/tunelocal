"""Command-line entry point. Defines the commands and their options."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from tunelocal import __version__
from tunelocal.commands import run_baseline, run_chat, run_check, run_compare, run_init, run_train
from tunelocal.config import CONFIG_FILE
from tunelocal.errors import UserError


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
    _add_data_argument(check)
    check.set_defaults(run=run_check)

    baseline = commands.add_parser(
        "baseline",
        help="score the original model, to see if fine-tuning is worth it",
        description=(
            "Score the original model on validation examples. "
            "The test examples are set aside for the final comparison."
        ),
    )
    _add_data_argument(baseline)
    _add_config_options(baseline)
    baseline.set_defaults(run=run_baseline)

    train = commands.add_parser(
        "train",
        help="fine-tune the model on your examples",
        description=(
            "Fine-tune the model with LoRA, keep the version with the lowest validation loss, "
            "and score it on the validation examples. "
            "The options below override the settings file."
        ),
    )
    _add_data_argument(train)
    _add_config_options(train)
    train.add_argument("--passes", type=int, help="times to go through the training examples")
    train.add_argument("--learning-rate", type=float, help="how big each learning step is")
    train.add_argument("--batch-size", type=int, help="examples studied per step")
    train.add_argument(
        "--save-memory",
        action=argparse.BooleanOptionalAction,
        help="train slower, but with less memory",
    )
    train.set_defaults(run=run_train)

    compare = commands.add_parser(
        "compare",
        help="compare the original and tuned models on unseen examples",
        description=(
            "Give the original and the tuned model the same test examples, "
            "which were not used for training or for choosing the best version."
        ),
    )
    _add_run_options(compare)
    compare.set_defaults(run=run_compare)

    chat = commands.add_parser(
        "chat",
        help="talk to your tuned model",
        description="Type messages and see how your tuned model answers. Nothing is saved.",
    )
    _add_run_options(chat)
    chat.set_defaults(run=run_chat)
    return parser


def _add_data_argument(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("data", type=Path, help="the dataset, a .jsonl file")


def _add_config_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--config", type=Path, help=f"the settings file (default: {CONFIG_FILE} next to the data)"
    )
    parser.add_argument("--model", help="use this model instead of the one in the settings file")


def _add_run_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "project",
        nargs="?",
        type=Path,
        default=Path("."),
        help="the folder that holds your data and runs (default: the current folder)",
    )
    parser.add_argument(
        "--run",
        dest="run_folder",
        type=Path,
        metavar="FOLDER",
        help="use this training run instead of the latest one",
    )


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
