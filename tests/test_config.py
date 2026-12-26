from importlib.resources import files
from pathlib import Path

import pytest

from tunelocal.config import Training, load_config
from tunelocal.errors import UserError

VALID = 'model = "m"\ninstructions = "i"\n'


def write(tmp_path: Path, content: str) -> Path:
    path = tmp_path / "tunelocal.toml"
    path.write_text(content, encoding="utf-8")
    return path


def test_sample_config_loads() -> None:
    config = load_config(Path(str(files("tunelocal") / "sample" / "tunelocal.toml")))

    assert config.model == "mlx-community/Qwen2.5-1.5B-Instruct-4bit"
    assert config.instructions.startswith("Sort the to-do note.")
    assert config.training == Training()


def test_missing_training_section_uses_the_defaults(tmp_path: Path) -> None:
    config = load_config(write(tmp_path, 'model = "m"\ninstructions = "i"'))

    assert config.training == Training()


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("model = ", "is not valid TOML"),
        ('model = "m"', '"instructions" in .* must be text'),
        ('model = " "\ninstructions = "i"', '"model" in .* cannot be empty'),
        ('model = 3\ninstructions = "i"', '"model" in .* must be text'),
        ('model = "m"\ninstructions = "i"\nmodle = "x"', "Unknown setting in .*: modle"),
        (VALID + "training = 3", "must be a section"),
        (VALID + "[training]\nepochs = 3", r"Unknown setting in \[training\] .*: epochs"),
        (VALID + "[training]\npasses = 0", '"passes" must be a whole number'),
        (VALID + "[training]\nbatch_size = 2.5", '"batch_size" must be a whole number'),
        (VALID + "[training]\nlearning_rate = 0", '"learning_rate" must be a number above 0'),
        (VALID + "[training]\nsave_memory = 1", '"save_memory" must be true or false'),
    ],
)
def test_bad_config_is_explained(content: str, message: str, tmp_path: Path) -> None:
    with pytest.raises(UserError, match=message):
        load_config(write(tmp_path, content))


def test_missing_config_is_explained(tmp_path: Path) -> None:
    with pytest.raises(UserError, match="No settings file"):
        load_config(tmp_path / "tunelocal.toml")
