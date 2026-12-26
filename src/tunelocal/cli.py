"""Command-line entry point. Parses arguments and hands off to the other modules."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from tunelocal import __version__
from tunelocal.errors import UserError
from tunelocal.init import create_sample_project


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
    return parser


def run_init(args: argparse.Namespace) -> None:
    for path in create_sample_project(args.directory):
        print(f"Created {path}")
    print("\nOpen both files to see the examples and the settings.")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if "run" not in args:
        parser.print_help()
        return 0
    try:
        args.run(args)
    except UserError as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
