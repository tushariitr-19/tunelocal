"""Print results for people to read."""

from collections.abc import Sequence

from tunelocal.compare import AnswerPair, Comparison
from tunelocal.data import Report
from tunelocal.evaluate import Answer, Scores
from tunelocal.train import TrainingResult

WRONG_ANSWERS_SHOWN = 5
FIXED_ANSWERS_SHOWN = 3

VERDICTS = {
    "better": "The tuned model is better.",
    "worse": "The tuned model is WORSE than the original. Do not use it as it is.",
    "unclear": "Too close to call. This difference could easily be luck.",
}


def print_training(result: TrainingResult) -> None:
    losses = result.log.validation_loss
    print(
        f"\nKept the version from step {result.kept_step} of {result.steps}, "
        f"with the lowest validation loss: {losses[result.kept_step]:.3f}"
    )
    print(f"Peak memory: {result.log.peak_memory_gb:.1f} GB\n")


def print_scores(scores: Scores) -> None:
    rows = _score_rows(scores)
    width = max(len(label) for label, _ in rows)
    for label, count in rows:
        print(f"  {label:<{width}}  {count:>4} of {scores.total}  {count / scores.total:>4.0%}")


def print_comparison(comparison: Comparison) -> None:
    original, tuned = _score_rows(comparison.original), _score_rows(comparison.tuned)
    total = comparison.original.total
    width = max(len(label) for label, _ in original)
    print(f"\nResults on {total} unseen examples")
    print(f"  {'':<{width}}  {'Original':>11}  {'Tuned':>11}")
    for (label, before), (_, after) in zip(original, tuned, strict=True):
        cells = [f"{count} ({count / total:.0%})" for count in (before, after)]
        print(f"  {label:<{width}}  {cells[0]:>11}  {cells[1]:>11}")

    fixed, broken = comparison.fixed, comparison.broken
    print(f"\nTuning fixed {len(fixed)} answers and broke {len(broken)}.")
    print(VERDICTS[comparison.verdict])
    if comparison.original.valid_json is None:
        print("Your answers are not JSON, so only identical text counts as correct.")
        print("Read the answers yourself to judge whether they are good.")

    _print_pairs("Fixed by tuning", fixed, FIXED_ANSWERS_SHOWN)
    _print_pairs("Tuned model got wrong", broken + comparison.still_wrong, WRONG_ANSWERS_SHOWN)


def _print_pairs(title: str, pairs: Sequence[AnswerPair], limit: int) -> None:
    if not pairs:
        return
    print(f"\n{title} ({min(len(pairs), limit)} of {len(pairs)}):")
    for pair in pairs[:limit]:
        print(f"  Prompt:   {pair.original.example.prompt}")
        print(f"  Expected: {pair.original.example.completion}")
        print(f"  Original: {pair.original.text.strip()}")
        print(f"  Tuned:    {pair.tuned.text.strip()}\n")


def _score_rows(scores: Scores) -> list[tuple[str, int]]:
    rows = []
    if scores.valid_json is not None:
        rows.append(("Valid JSON", scores.valid_json))
    rows += [(f'"{name}" correct', count) for name, count in (scores.fields or {}).items()]
    rows.append(("Fully correct", scores.exact))
    return rows


def print_wrong_answers(answers: Sequence[Answer]) -> None:
    wrong = [answer for answer in answers if not answer.is_correct]
    if not wrong:
        return
    print(f"\nWrong answers ({min(len(wrong), WRONG_ANSWERS_SHOWN)} of {len(wrong)}):")
    for answer in wrong[:WRONG_ANSWERS_SHOWN]:
        print(f"  Prompt:   {answer.example.prompt}")
        print(f"  Expected: {answer.example.completion}")
        print(f"  Got:      {answer.text.strip()}\n")


def print_report(report: Report) -> None:
    for problem in report.problems:
        print(f"{problem.severity.upper()}: {problem.message}\n  Fix: {problem.fix}\n")

    print(f"Usable examples: {len(report.examples)}")
    if report.has_errors:
        print("Fix the errors above before training.")
    elif report.problems:
        print("You can train with this data, but fixing the warnings may improve the results.")
    else:
        print("No problems found. This data is ready for training.")
