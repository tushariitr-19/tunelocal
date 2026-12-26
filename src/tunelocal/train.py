"""Fine-tune a model and keep the version that did best on the validation examples."""

import json
import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from tunelocal.backend import (
    TRAIN_FILE,
    VALIDATION_FILE,
    TrainingLog,
    chat_messages,
    keep_checkpoint,
    train_adapter,
)
from tunelocal.config import Config
from tunelocal.data import Example
from tunelocal.errors import UserError
from tunelocal.split import Split

CHECKS_PER_RUN = 12


@dataclass(frozen=True)
class TrainingResult:
    adapter: Path
    steps: int
    kept_step: int
    log: TrainingLog


def fine_tune(config: Config, split: Split, folder: Path) -> TrainingResult:
    batch_size = config.training.batch_size
    smallest = min(len(split.train), len(split.validation))
    if batch_size > smallest:
        raise UserError(
            f"batch_size is {batch_size}, but there are only {smallest} examples "
            "in the smallest set.\nLower batch_size or add more examples."
        )

    data_folder = folder / "training-data"
    data_folder.mkdir()
    _write_chats(data_folder / TRAIN_FILE, config.instructions, split.train)
    _write_chats(data_folder / VALIDATION_FILE, config.instructions, split.validation)

    adapter = folder / "adapter"
    steps = config.training.passes * (len(split.train) // batch_size)
    check_every = max(1, steps // CHECKS_PER_RUN)
    log = train_adapter(config.model, data_folder, adapter, config.training, steps, check_every)

    kept_step = _best_step(log)
    keep_checkpoint(adapter, kept_step)
    return TrainingResult(adapter, steps, kept_step, log)


def _best_step(log: TrainingLog) -> int:
    """The trained step with the lowest validation loss. Step 0 is the untrained model."""
    losses = {
        step: loss for step, loss in log.validation_loss.items() if step > 0 and math.isfinite(loss)
    }
    if not losses:
        raise UserError(
            "Training became unstable and produced no usable model.\n"
            "Lower learning_rate, for example to a tenth of its current value, and try again."
        )
    return min(losses, key=losses.__getitem__)


def _write_chats(path: Path, instructions: str, examples: Iterable[Example]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for example in examples:
            messages = chat_messages(instructions, example.prompt)
            messages.append({"role": "assistant", "content": example.completion})
            file.write(json.dumps({"messages": messages}, ensure_ascii=False) + "\n")
