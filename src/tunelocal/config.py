"""Read the settings file."""

import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

from tunelocal.errors import UserError

CONFIG_FILE = "tunelocal.toml"


@dataclass(frozen=True)
class Config:
    model: str
    instructions: str


def load_config(path: Path) -> Config:
    try:
        settings = tomllib.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as error:
        raise UserError(
            f"No settings file at {path}.\n"
            "Create one with: tunelocal init my-project\n"
            "Or point to an existing one with: --config path/to/tunelocal.toml"
        ) from error
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as error:
        raise UserError(f"{path} is not valid TOML: {error}") from error
    except OSError as error:
        raise UserError(f"Could not read {path}: {error.strerror}.") from error

    names = {field.name for field in fields(Config)}
    unknown = sorted(settings.keys() - names)
    if unknown:
        raise UserError(
            f"Unknown setting in {path}: {', '.join(unknown)}.\n"
            f"Allowed settings: {', '.join(sorted(names))}."
        )
    for name in sorted(names):
        value = settings.get(name)
        if not isinstance(value, str) or not value.strip():
            raise UserError(f'"{name}" in {path} must be text and cannot be empty.')

    return Config(model=settings["model"].strip(), instructions=settings["instructions"].strip())
