import json
import math
from pathlib import Path

import pytest

from tunelocal import cli, commands, train
from tunelocal.backend import ADAPTER_FILE, TrainingLog, keep_checkpoint
from tunelocal.config import Training


class FakeTrainer:
    """Saves an adapter at each check, as mlx-lm does, with chosen validation losses."""

    def __init__(self, losses: dict[int, float]) -> None:
        self.losses = losses
        self.settings: Training | None = None
        self.steps = 0
        self.chats: list[dict[str, list[dict[str, str]]]] = []

    def __call__(
        self,
        model_name: str,
        data_folder: Path,
        adapter_folder: Path,
        settings: Training,
        steps: int,
        check_every: int,
    ) -> TrainingLog:
        self.settings, self.steps = settings, steps
        lines = (data_folder / "train.jsonl").read_text(encoding="utf-8").splitlines()
        self.chats = [json.loads(line) for line in lines]
        adapter_folder.mkdir()
        for step in self.losses:
            (adapter_folder / f"{step:07d}_{ADAPTER_FILE}").write_text(f"step {step}")
        (adapter_folder / ADAPTER_FILE).write_text("last step")
        return TrainingLog({10: 0.5}, self.losses, 2.5)


class FakeModel:
    def answer(self, instructions: str, prompt: str) -> str:
        return '{"list": "home", "priority": "high"}'


@pytest.fixture
def data(tmp_path: Path) -> Path:
    assert cli.main(["init", str(tmp_path)]) == 0
    return tmp_path / "data.jsonl"


@pytest.fixture
def loaded(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Contents of each adapter that was loaded for scoring."""
    adapters: list[str] = []

    def fake_load(name: str, adapter: Path) -> FakeModel:
        adapters.append((adapter / ADAPTER_FILE).read_text())
        return FakeModel()

    monkeypatch.setattr(commands, "load_model", fake_load)
    return adapters


def use_trainer(monkeypatch: pytest.MonkeyPatch, losses: dict[int, float]) -> FakeTrainer:
    trainer = FakeTrainer(losses)
    monkeypatch.setattr(train, "train_adapter", trainer)
    return trainer


def test_train_keeps_the_best_version_and_scores_it(
    data: Path,
    loaded: list[str],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # Step 0 is the untrained model, so it must never be chosen.
    trainer = use_trainer(monkeypatch, {0: 0.01, 18: 0.4, 36: 0.2, 54: 0.3})

    assert cli.main(["train", str(data)]) == 0

    [run] = (data.parent / "runs").iterdir()
    assert loaded == ["step 36"]
    assert [path.name for path in (run / "adapter").iterdir()] == [ADAPTER_FILE]
    assert json.loads((run / "training.json").read_text())["kept_step"] == 36
    assert json.loads((run / "scores.json").read_text())["total"] == 96
    assert trainer.steps == 216
    output = capsys.readouterr().out
    assert "Kept the version from step 36 of 216" in output
    assert "Tuned model on the validation examples" in output


def test_model_is_trained_on_instructions_prompt_and_answer(
    data: Path, loaded: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = use_trainer(monkeypatch, {18: 0.4})

    assert cli.main(["train", str(data)]) == 0

    assert len(trainer.chats) == 288
    messages = trainer.chats[0]["messages"]
    assert [message["role"] for message in messages] == ["system", "user", "assistant"]
    assert messages[0]["content"].startswith("Sort the to-do note.")
    assert json.loads(messages[2]["content"]).keys() == {"list", "priority"}


def test_test_examples_are_never_given_to_the_trainer(
    data: Path, loaded: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    use_trainer(monkeypatch, {18: 0.4})

    assert cli.main(["train", str(data)]) == 0

    [run] = (data.parent / "runs").iterdir()
    given = "".join(path.read_text() for path in (run / "training-data").iterdir())
    held_out = (run / "split" / "test.jsonl").read_text().splitlines()
    assert len(held_out) == 96
    assert not any(json.dumps(json.loads(line)["prompt"]) in given for line in held_out)


def test_options_override_the_settings_file(
    data: Path, loaded: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    trainer = use_trainer(monkeypatch, {18: 0.4})
    options = ["--passes", "1", "--learning-rate", "0.001", "--batch-size", "2", "--save-memory"]

    assert cli.main(["train", str(data), *options]) == 0

    assert trainer.settings == Training(1, 0.001, 2, True)
    assert trainer.steps == 144


def test_unstable_training_is_explained(
    data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_trainer(monkeypatch, {0: 1.0, 18: math.nan})

    assert cli.main(["train", str(data)]) == 1

    assert "Lower learning_rate" in capsys.readouterr().err


def test_batch_size_larger_than_the_data_is_explained(
    data: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    use_trainer(monkeypatch, {18: 0.4})

    assert cli.main(["train", str(data), "--batch-size", "97"]) == 1

    assert "only 96 examples" in capsys.readouterr().err


def test_last_step_without_a_checkpoint_keeps_the_final_adapter(tmp_path: Path) -> None:
    (tmp_path / ADAPTER_FILE).write_text("final")
    (tmp_path / f"0000018_{ADAPTER_FILE}").write_text("step 18")

    keep_checkpoint(tmp_path, 20)

    assert [path.name for path in tmp_path.iterdir()] == [ADAPTER_FILE]
    assert (tmp_path / ADAPTER_FILE).read_text() == "final"
