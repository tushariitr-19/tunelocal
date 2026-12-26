from pathlib import Path

import pytest

from tunelocal.cli import main


def test_init_creates_the_sample_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    project = tmp_path / "new" / "project"

    assert main(["init", str(project)]) == 0

    assert sorted(path.name for path in project.iterdir()) == ["data.jsonl", "tunelocal.toml"]
    assert str(project / "data.jsonl") in capsys.readouterr().out


def test_init_uses_the_current_folder_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert main(["init"]) == 0

    assert (tmp_path / "data.jsonl").is_file()


@pytest.mark.parametrize("name", ["data.jsonl", "tunelocal.toml"])
def test_init_never_overwrites_existing_files(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / name).write_text("mine")

    assert main(["init", str(tmp_path)]) == 1

    assert (tmp_path / name).read_text() == "mine"
    assert [path.name for path in tmp_path.iterdir()] == [name]
    assert "Nothing was changed" in capsys.readouterr().err


def test_init_explains_when_the_folder_is_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    file = tmp_path / "notes.txt"
    file.write_text("mine")

    assert main(["init", str(file)]) == 1

    assert capsys.readouterr().err.startswith("Error: Could not write to")
    assert file.read_text() == "mine"
