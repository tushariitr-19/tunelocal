from collections.abc import Iterator
from pathlib import Path

import pytest

from tunelocal import cli, commands
from tunelocal.backend import ADAPTER_FILE
from tunelocal.chat import chat
from tunelocal.config import Config
from tunelocal.data import Example
from tunelocal.runs import save_inputs
from tunelocal.split import Split


class FakeModel:
    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def answer(self, instructions: str, prompt: str) -> str:
        self.asked.append((instructions, prompt))
        return f"answer to {prompt}\n"


def type_in(monkeypatch: pytest.MonkeyPatch, *entries: str | type[BaseException]) -> None:
    """Pretend the user types these lines. An exception stands for a key such as Ctrl+D."""
    remaining: Iterator[str | type[BaseException]] = iter(entries)

    def fake_input(prompt: str) -> str:
        entry = next(remaining)
        if isinstance(entry, str):
            return entry
        raise entry

    monkeypatch.setattr("builtins.input", fake_input)


def test_each_message_is_answered_on_its_own(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    model = FakeModel()
    type_in(monkeypatch, "buy milk", "", "   ", " call mum ", "exit")

    chat(model, "Sort it.")

    assert model.asked == [("Sort it.", "buy milk"), ("Sort it.", "call mum")]
    assert "answer to buy milk\n\nanswer to call mum\n\n" in capsys.readouterr().out


@pytest.mark.parametrize("leave", ["exit", "QUIT", EOFError, KeyboardInterrupt])
def test_leaving_is_clean(
    leave: str | type[BaseException], monkeypatch: pytest.MonkeyPatch
) -> None:
    model = FakeModel()
    type_in(monkeypatch, leave)

    chat(model, "Sort it.")

    assert model.asked == []


def test_chat_command_uses_the_adapter_and_instructions_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = tmp_path / "runs" / "train-1"
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / ADAPTER_FILE).write_text("adapter")
    (run / "training.json").write_text("{}")
    examples = [Example(1, "note", "answer")]
    save_inputs(run, Config("base/model", "Sort it."), Split(examples, examples, examples))
    before = sorted(tmp_path.rglob("*"))
    model = FakeModel()
    loaded: list[tuple[str, Path]] = []

    def fake_load(name: str, adapter: Path) -> FakeModel:
        loaded.append((name, adapter))
        return model

    monkeypatch.setattr(commands, "load_model", fake_load)
    type_in(monkeypatch, "buy milk", "exit")

    assert cli.main(["chat", str(tmp_path)]) == 0

    assert loaded == [("base/model", run / "adapter")]
    assert model.asked == [("Sort it.", "buy milk")]
    assert sorted(tmp_path.rglob("*")) == before


def test_chat_without_a_training_run_is_explained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["chat", str(tmp_path)]) == 1

    assert "No finished training run" in capsys.readouterr().err
