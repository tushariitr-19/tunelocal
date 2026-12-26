from importlib.resources import files
from pathlib import Path

import pytest

from tunelocal.config import load_config
from tunelocal.errors import UserError


def write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "tunelocal.toml"
    path.write_text(content, encoding="utf-8")
    return path


def test_sample_config_loads() -> None:
    config = load_config(Path(str(files("tunelocal") / "sample" / "tunelocal.toml")))

    assert config.model == "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    assert config.instructions.startswith("Sort the to-do note.")


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("model = ", "is not valid TOML"),
        ('model = "m"', '"instructions" in .* must be text'),
        ('model = " "\ninstructions = "i"', '"model" in .* cannot be empty'),
        ('model = 3\ninstructions = "i"', '"model" in .* must be text'),
        ('model = "m"\ninstructions = "i"\nmodle = "x"', "Unknown setting in .*: modle"),
    ],
)
def test_bad_config_is_explained(content: str, message: str, tmp_path: Path) -> None:
    with pytest.raises(UserError, match=message):
        load_config(write(tmp_path, content))


def test_missing_config_is_explained(tmp_path: Path) -> None:
    with pytest.raises(UserError, match="No settings file"):
        load_config(tmp_path / "tunelocal.toml")
