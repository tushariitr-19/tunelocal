"""Command-line entry point. Parses arguments and hands off to the other modules."""

import argparse
from collections.abc import Sequence

from tunelocal import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tunelocal",
        description=(
            "Fine-tune a small LLM on your own examples, locally on your Mac, "
            "and see if it actually improved."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit code."""
    parser = build_parser()
    parser.parse_args(argv)
    parser.print_help()
    return 0
