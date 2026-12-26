import json
from pathlib import Path

import pytest

from tunelocal import cli, commands
from tunelocal.backend import ADAPTER_FILE
from tunelocal.compare import AnswerPair, chance_of_luck, compare_answers
from tunelocal.config import Config
from tunelocal.data import Example
from tunelocal.evaluate import score_answers
from tunelocal.runs import save_inputs
from tunelocal.split import Split

RIGHT, WRONG = '{"list": "home"}', '{"list": "admin"}'


class FakeModel:
    def __init__(self, right: set[str]) -> None:
        self.right = right

    def answer(self, instructions: str, prompt: str) -> str:
        assert instructions == "Sort it."
        return RIGHT if prompt in self.right else WRONG


def add_run(project: Path, name: str, answer: str = RIGHT, finished: bool = True) -> Path:
    run = project / "runs" / name
    (run / "adapter").mkdir(parents=True)
    (run / "adapter" / ADAPTER_FILE).write_text(name)
    test = [Example(line, f"note {line}", answer) for line in range(1, 21)]
    other = [Example(99, "not a test note", answer)]
    save_inputs(run, Config("base/model", "Sort it."), Split(other, other, test))
    if finished:
        (run / "training.json").write_text("{}")
    return run


def use_models(monkeypatch: pytest.MonkeyPatch, original: int, tuned: int) -> list[str]:
    """Make each model answer its first notes correctly. Returns the adapters that get loaded."""
    loaded: list[str] = []

    def fake_load(name: str, adapter: Path | None = None) -> FakeModel:
        assert name == "base/model"
        if adapter:
            loaded.append((adapter / ADAPTER_FILE).read_text())
        right = tuned if adapter else original
        return FakeModel({f"note {line}" for line in range(1, right + 1)})

    monkeypatch.setattr(commands, "load_model", fake_load)
    return loaded


@pytest.mark.parametrize(
    ("original", "tuned", "verdict", "message"),
    [
        (5, 18, "better", "The tuned model is better."),
        (18, 5, "worse", "The tuned model is WORSE"),
        (10, 12, "unclear", "Too close to call."),
        (20, 20, "unclear", "Too close to call."),
    ],
)
def test_compare_gives_an_honest_verdict(
    original: int,
    tuned: int,
    verdict: str,
    message: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    add_run(tmp_path, "train-1")
    use_models(monkeypatch, original, tuned)

    assert cli.main(["compare", str(tmp_path)]) == 0

    assert message in capsys.readouterr().out
    [saved] = (tmp_path / "runs").glob("compare-*/comparison.json")
    summary = json.loads(saved.read_text())
    assert summary["verdict"] == verdict
    assert (summary["original"]["exact"], summary["tuned"]["exact"]) == (original, tuned)
    assert summary["original"]["total"] == 20


def test_output_shows_answers_the_tuned_model_got_wrong(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    add_run(tmp_path, "train-1")
    use_models(monkeypatch, 0, 19)

    assert cli.main(["compare", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "Tuning fixed 19 answers and broke 0." in output
    assert "Tuned model got wrong (1 of 1):\n  Prompt:   note 20" in output


def test_latest_finished_run_is_used(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("train-20260101-100000", "train-20260102-100000"):
        add_run(tmp_path, name)
    add_run(tmp_path, "train-20260103-100000", finished=False)
    loaded = use_models(monkeypatch, 5, 18)

    assert cli.main(["compare", str(tmp_path)]) == 0

    assert loaded == ["train-20260102-100000"]


def test_a_specific_run_can_be_chosen(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    older = add_run(tmp_path, "train-1")
    add_run(tmp_path, "train-2")
    loaded = use_models(monkeypatch, 5, 18)

    assert cli.main(["compare", "--run", str(older)]) == 0

    assert loaded == ["train-1"]


def test_plain_text_answers_are_flagged_for_human_judgment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    add_run(tmp_path, "train-1", answer="a friendly reply")
    use_models(monkeypatch, 5, 18)

    assert cli.main(["compare", str(tmp_path)]) == 0

    output = capsys.readouterr().out
    assert "Read the answers yourself" in output
    assert "Valid JSON" not in output


def test_missing_and_damaged_runs_are_explained(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["compare", str(tmp_path)]) == 1
    assert "No finished training run" in capsys.readouterr().err

    run = add_run(tmp_path, "train-1")
    (run / "adapter" / ADAPTER_FILE).unlink()
    assert cli.main(["compare", str(tmp_path)]) == 1
    assert "has no trained adapter" in capsys.readouterr().err

    (run / "config.json").write_text("{}")
    assert cli.main(["compare", str(tmp_path)]) == 1
    assert "is not a complete training run" in capsys.readouterr().err


def test_chance_of_luck_matches_known_values() -> None:
    assert chance_of_luck(0, 0) == 1
    assert chance_of_luck(5, 5) == 1
    assert chance_of_luck(5, 0) == pytest.approx(0.0625)
    assert chance_of_luck(0, 6) == pytest.approx(0.03125)
    assert chance_of_luck(8, 2) == pytest.approx(0.109375)


def test_every_answer_lands_in_one_group() -> None:
    examples = [Example(line, f"note {line}", RIGHT) for line in range(1, 5)]

    comparison = compare_answers(
        score_answers(examples, [RIGHT, RIGHT, WRONG, WRONG]),
        score_answers(examples, [RIGHT, WRONG, RIGHT, WRONG]),
    )

    def lines(pairs: list[AnswerPair]) -> list[int]:
        return [pair.original.example.line for pair in pairs]

    assert lines(comparison.broken) == [2]
    assert lines(comparison.fixed) == [3]
    assert lines(comparison.still_wrong) == [4]
