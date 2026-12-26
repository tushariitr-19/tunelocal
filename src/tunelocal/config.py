"""Read the settings file."""

import math
import tomllib
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from tunelocal.errors import UserError

CONFIG_FILE = "tunelocal.toml"


@dataclass(frozen=True)
class Training:
    passes: int = 3
    learning_rate: float = 1e-4
    batch_size: int = 4
    save_memory: bool = False

    def __post_init__(self) -> None:
        for name in ("passes", "batch_size"):
            value = getattr(self, name)
            if type(value) is not int or value < 1:
                raise UserError(f'"{name}" must be a whole number of at least 1, not {value!r}.')
        rate = self.learning_rate
        if type(rate) not in (int, float) or not math.isfinite(rate) or rate <= 0:
            raise UserError(f'"learning_rate" must be a number above 0, not {rate!r}.')
        if type(self.save_memory) is not bool:
            raise UserError(f'"save_memory" must be true or false, not {self.save_memory!r}.')


@dataclass(frozen=True)
class Config:
    model: str
    instructions: str
    training: Training = field(default_factory=Training)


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

    _reject_unknown(settings, [f.name for f in fields(Config)], str(path))
    for name in ("model", "instructions"):
        value = settings.get(name)
        if not isinstance(value, str) or not value.strip():
            raise UserError(f'"{name}" in {path} must be text and cannot be empty.')

    training = settings.get("training", {})
    if not isinstance(training, dict):
        raise UserError(f'"training" in {path} must be a section that starts with [training].')
    _reject_unknown(training, [f.name for f in fields(Training)], f"[training] in {path}")

    return Config(
        model=settings["model"].strip(),
        instructions=settings["instructions"].strip(),
        training=Training(**training),
    )


def _reject_unknown(settings: Mapping[str, Any], allowed: Collection[str], where: str) -> None:
    unknown = sorted(settings.keys() - set(allowed))
    if unknown:
        raise UserError(
            f"Unknown setting in {where}: {', '.join(unknown)}.\n"
            f"Allowed settings: {', '.join(allowed)}."
        )
