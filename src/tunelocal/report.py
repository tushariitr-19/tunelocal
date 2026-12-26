"""Print results for people to read."""

from collections.abc import Sequence

from tunelocal.data import Report
from tunelocal.evaluate import Answer, Scores
from tunelocal.train import TrainingResult

WRONG_ANSWERS_SHOWN = 5


def print_training(result: TrainingResult) -> None:
    losses = result.log.validation_loss
    print(
        f"\nKept the version from step {result.kept_step} of {result.steps}, "
        f"with the lowest validation loss: {losses[result.kept_step]:.3f}"
    )
    print(f"Peak memory: {result.log.peak_memory_gb:.1f} GB\n")


def print_scores(scores: Scores) -> None:
    rows = []
    if scores.valid_json is not None:
        rows.append(("Valid JSON", scores.valid_json))
    rows += [(f'"{name}" correct', count) for name, count in (scores.fields or {}).items()]
    rows.append(("Fully correct", scores.exact))

    width = max(len(label) for label, _ in rows)
    for label, count in rows:
        print(f"  {label:<{width}}  {count:>4} of {scores.total}  {count / scores.total:>4.0%}")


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
