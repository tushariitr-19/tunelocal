import json
import sys
from pathlib import Path

import pytest

from tunelocal import cli, commands
from tunelocal.backend import load_model
from tunelocal.errors import UserError


class FakeModel:
    """Always gives the same answer and remembers what it was asked."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def answer(self, instructions: str, prompt: str) -> str:
        self.asked.append((instructions, prompt))
        return '{"list": "home", "priority": "high"}'


@pytest.fixture
def project(tmp_path: Path) -> Path:
    assert cli.main(["init", str(tmp_path)]) == 0
    return tmp_path


@pytest.fixture
def model(monkeypatch: pytest.MonkeyPatch) -> FakeModel:
    fake = FakeModel()
    monkeypatch.setattr(commands, "load_model", lambda name: fake)
    return fake


def read_jsonl(path: Path) -> list[dict[str, str]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_baseline_scores_only_validation_examples_and_saves_them(
    project: Path, model: FakeModel, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["baseline", str(project / "data.jsonl")]) == 0

    [run] = (project / "runs").iterdir()
    validation = [example["prompt"] for example in read_jsonl(run / "split" / "validation.jsonl")]
    assert [prompt for _, prompt in model.asked] == validation
    assert all(text.startswith("Sort the to-do note.") for text, _ in model.asked)

    scores = json.loads((run / "scores.json").read_text())
    assert scores["total"] == scores["valid_json"] == 96
    assert (
        sum(1 for answer in read_jsonl(run / "answers.jsonl") if answer["correct"])
        == (scores["exact"])
    )
    output = capsys.readouterr().out
    assert "96 test (not used here)" in output
    assert "Valid JSON" in output


def test_model_option_overrides_the_settings_file(project: Path, model: FakeModel) -> None:
    assert cli.main(["baseline", str(project / "data.jsonl"), "--model", "other/model"]) == 0

    [run] = (project / "runs").iterdir()
    assert json.loads((run / "config.json").read_text())["model"] == "other/model"


def test_dataset_with_errors_is_refused(
    project: Path, model: FakeModel, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / "data.jsonl").write_text("oops")

    assert cli.main(["baseline", str(project / "data.jsonl")]) == 1

    assert "has errors. See them with: tunelocal check" in capsys.readouterr().err
    assert model.asked == []
    assert not (project / "runs").exists()


def test_stopping_with_ctrl_c_is_not_a_crash(
    project: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def interrupt(name: str) -> None:
        raise KeyboardInterrupt

    monkeypatch.setattr(commands, "load_model", interrupt)

    assert cli.main(["baseline", str(project / "data.jsonl")]) == 130
    assert "Stopped." in capsys.readouterr().err


def test_other_machines_get_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sys, "platform", "linux")

    with pytest.raises(UserError, match="needs a Mac with Apple silicon"):
        load_model("any/model")
