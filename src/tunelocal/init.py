"""Create a starter folder with a sample dataset and a config file."""

from importlib.resources import files
from pathlib import Path

from tunelocal.config import CONFIG_FILE
from tunelocal.errors import UserError

DATA_FILE = "data.jsonl"


def create_sample_project(directory: Path) -> list[Path]:
    """Write the sample files into directory and return their paths.

    Nothing is written if any of the files already exists.
    """
    targets = {name: directory / name for name in (DATA_FILE, CONFIG_FILE)}

    existing = [name for name, path in targets.items() if path.exists()]
    if existing:
        raise UserError(
            f"{' and '.join(existing)} already in {directory}. Nothing was changed.\n"
            "Choose another folder, for example: tunelocal init my-project"
        )

    sample = files("tunelocal") / "sample"
    try:
        directory.mkdir(parents=True, exist_ok=True)
        for name, path in targets.items():
            with path.open("xb") as file:
                file.write((sample / name).read_bytes())
    except OSError as error:
        raise UserError(
            f"Could not write to {directory}: {error.strerror}.\n"
            "Choose a folder you can write to, for example: tunelocal init my-project"
        ) from error

    return list(targets.values())
