import json
from importlib.resources import files
from pathlib import Path

import pytest

from tunelocal.cli import main
from tunelocal.data import Report, check_dataset
from tunelocal.errors import UserError

BROKEN = Path(__file__).parent.parent / "examples" / "broken"


def line(prompt: object = "buy milk", completion: object = "shopping") -> str:
    return json.dumps({"prompt": prompt, "completion": completion})


def check(tmp_path: Path, *lines: str) -> Report:
    path = tmp_path / "data.jsonl"
    path.write_text("\n".join(lines), encoding="utf-8")
    return check_dataset(path)


def messages(report: Report, severity: str) -> list[str]:
    return [problem.message for problem in report.problems if problem.severity == severity]


def test_sample_dataset_has_no_problems() -> None:
    report = check_dataset(Path(str(files("tunelocal") / "sample" / "data.jsonl")))

    assert len(report.examples) == 480
    assert report.problems == []


@pytest.mark.parametrize(
    ("bad_line", "message"),
    [
        ("{'prompt': 'single quotes'}", "Invalid JSON on line 2"),
        ('"just text"', "Not a JSON object on line 2"),
        ('{"prompt": "no answer"}', '"completion" is missing on line 2'),
        ('{"completion": "no question"}', '"prompt" is missing on line 2'),
        (line(prompt="  "), '"prompt" is empty on line 2'),
        (line(completion=""), '"completion" is empty on line 2'),
        (line(completion={"list": "home"}), '"completion" is not text on line 2'),
        (line(prompt=None), '"prompt" is not text on line 2'),
    ],
)
def test_unusable_line_is_an_error(bad_line: str, message: str, tmp_path: Path) -> None:
    report = check(tmp_path, line(), bad_line)

    assert messages(report, "error") == [message]
    assert [example.line for example in report.examples] == [1]


def test_blank_lines_are_ignored_but_still_counted(tmp_path: Path) -> None:
    report = check(tmp_path, "", line(), "", "oops", "")

    assert messages(report, "error") == ["Invalid JSON on line 4"]


def test_unusual_line_separators_inside_text_are_kept(tmp_path: Path) -> None:
    raw = '{"prompt": "one\u2028two", "completion": "home"}'

    report = check(tmp_path, raw)

    assert report.examples[0].prompt == "one\u2028two"


def test_long_line_lists_are_shortened(tmp_path: Path) -> None:
    report = check(tmp_path, *["oops"] * 12)

    assert messages(report, "error") == [
        "Invalid JSON on lines 1, 2, 3, 4, 5, 6, 7, 8, 9, 10 and 2 more"
    ]


def test_same_prompt_with_different_answers_is_an_error(tmp_path: Path) -> None:
    report = check(tmp_path, line("call mum", "people"), line(), line("call  mum", "home"))

    assert messages(report, "error") == ["1 prompt with different answers: lines 1, 3"]


def test_duplicates_ignore_spacing_and_json_key_order(tmp_path: Path) -> None:
    report = check(
        tmp_path,
        line("buy milk", '{"list": "shopping", "priority": "low"}'),
        line(" buy  milk", '{"priority":"low","list":"shopping"}'),
    )

    assert not report.has_errors
    assert "Repeats of an earlier example on line 2" in messages(report, "warning")


def test_very_long_example_is_a_warning(tmp_path: Path) -> None:
    report = check(tmp_path, line(), line("long " * 2000))

    assert "Very long text on line 2" in messages(report, "warning")


def test_uneven_json_labels_are_a_warning(tmp_path: Path) -> None:
    lines = [line(f"note {i}", '{"list": "home"}') for i in range(10)]
    lines += [line(f"other {i}", '{"list": "health"}') for i in range(2)]

    assert 'Uneven "list" values: "home" appears 10 times, but "health" only 2' in messages(
        check(tmp_path, *lines), "warning"
    )


def test_uneven_plain_answers_are_a_warning(tmp_path: Path) -> None:
    lines = [line(f"note {i}", "yes") for i in range(10)] + [line("other", "no")]

    assert 'Uneven answers: "yes" appears 10 times, but "no" only 1' in messages(
        check(tmp_path, *lines), "warning"
    )


def test_free_text_answers_are_not_treated_as_labels(tmp_path: Path) -> None:
    lines = [line(f"note {i}", f"a unique answer {i}") for i in range(120)]

    assert check(tmp_path, *lines).problems == []


def test_too_few_examples_is_a_warning(tmp_path: Path) -> None:
    assert messages(check(tmp_path, line()), "warning") == ["Only 1 usable example"]


@pytest.mark.parametrize(
    ("content", "message"),
    [
        (b"", "is empty"),
        (b"\n \n", "is empty"),
        (b'[{"prompt": "a", "completion": "b"}]', "looks like a JSON list"),
        (b"\xff\xfe\x00", "is not a UTF-8 text file"),
    ],
)
def test_unreadable_file_is_explained(content: bytes, message: str, tmp_path: Path) -> None:
    path = tmp_path / "data.jsonl"
    path.write_bytes(content)

    with pytest.raises(UserError, match=message):
        check_dataset(path)


def test_missing_file_and_folder_are_explained(tmp_path: Path) -> None:
    with pytest.raises(UserError, match="does not exist"):
        check_dataset(tmp_path / "nope.jsonl")
    with pytest.raises(UserError, match="Could not read"):
        check_dataset(tmp_path)


def test_check_command_fails_only_on_errors(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["check", str(BROKEN / "errors.jsonl")]) == 1
    assert "Fix the errors above before training." in capsys.readouterr().out

    assert main(["check", str(BROKEN / "warnings.jsonl")]) == 0
    assert "You can train with this data" in capsys.readouterr().out

    assert main(["check", str(BROKEN / "json-list.json")]) == 1
    assert "looks like a JSON list" in capsys.readouterr().err
