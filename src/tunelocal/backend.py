"""The only module that talks to mlx-lm."""

import platform
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Protocol

from tunelocal.config import Training
from tunelocal.errors import UserError

MAX_ANSWER_TOKENS = 512
TRAINED_LAYERS = 16
SEED = 0

# File names that mlx-lm expects or creates.
TRAIN_FILE = "train.jsonl"
VALIDATION_FILE = "valid.jsonl"
ADAPTER_FILE = "adapters.safetensors"


class Model(Protocol):
    def answer(self, instructions: str, prompt: str) -> str:
        """Answer the prompt. The same input always gives the same output."""
        ...


@dataclass
class TrainingLog:
    """Losses by step, and the most memory used in GB."""

    training_loss: dict[int, float] = field(default_factory=dict)
    validation_loss: dict[int, float] = field(default_factory=dict)
    peak_memory_gb: float = 0.0


class MlxModel:
    def __init__(self, model: Any, tokenizer: Any) -> None:
        self._model = model
        self._tokenizer = tokenizer

    def answer(self, instructions: str, prompt: str) -> str:
        from mlx_lm import generate

        tokens = self._tokenizer.apply_chat_template(
            chat_messages(instructions, prompt), add_generation_prompt=True
        )
        # Without a sampler, mlx-lm always picks the most likely next token.
        return generate(self._model, self._tokenizer, tokens, max_tokens=MAX_ANSWER_TOKENS)


def chat_messages(instructions: str, prompt: str) -> list[dict[str, str]]:
    """The conversation the model sees, identical in training and when answering."""
    return [
        {"role": "system", "content": instructions},
        {"role": "user", "content": prompt},
    ]


def load_model(name: str, adapter: Path | None = None) -> Model:
    """Load a model from a local folder or from Hugging Face, downloading it on first use."""
    return MlxModel(*_load(name, adapter))


def train_adapter(
    model_name: str,
    data_folder: Path,
    adapter_folder: Path,
    settings: Training,
    steps: int,
    check_every: int,
) -> TrainingLog:
    """Fine-tune with LoRA, saving the adapter each time the validation loss is checked."""
    require_apple_silicon()
    import numpy
    from mlx_lm.lora import CONFIG_DEFAULTS, train_model
    from mlx_lm.tuner.callbacks import TrainingCallback
    from mlx_lm.tuner.datasets import load_dataset

    log = TrainingLog()

    class Recorder(TrainingCallback):
        def on_train_loss_report(self, train_info: dict[str, Any]) -> None:
            log.training_loss[train_info["iteration"]] = train_info["train_loss"]
            log.peak_memory_gb = max(log.peak_memory_gb, train_info["peak_memory"])

        def on_val_loss_report(self, val_info: dict[str, Any]) -> None:
            # mlx-lm measures this just before a step and saves the adapter just after it.
            # The first report is for the untrained model, which is step 0.
            measured_after = val_info["iteration"]
            step = measured_after + 1 if measured_after else 0
            log.validation_loss[step] = val_info["val_loss"]

    model, tokenizer = _load(model_name)
    options = {
        "model": model_name,
        "train": True,
        "data": str(data_folder),
        "adapter_path": str(adapter_folder),
        "mask_prompt": True,
        "num_layers": min(TRAINED_LAYERS, len(model.layers)),
        "iters": steps,
        "batch_size": settings.batch_size,
        "learning_rate": settings.learning_rate,
        "grad_checkpoint": settings.save_memory,
        "steps_per_eval": check_every,
        "save_every": check_every,
        "val_batches": -1,
        "seed": SEED,
    }
    args = SimpleNamespace(**{**CONFIG_DEFAULTS, **options})
    numpy.random.seed(SEED)  # Decides the order of the examples.
    train_set, validation_set, _ = load_dataset(args, tokenizer)
    train_model(args, model, train_set, validation_set, Recorder())
    return log


def keep_checkpoint(adapter_folder: Path, step: int) -> None:
    """Make the adapter saved at this step the final one and delete the other checkpoints.

    The very last step may have no checkpoint of its own, as it already is the final adapter.
    """
    chosen = adapter_folder / f"{step:07d}_{ADAPTER_FILE}"
    if chosen.exists():
        shutil.copyfile(chosen, adapter_folder / ADAPTER_FILE)
    for checkpoint in adapter_folder.glob(f"*_{ADAPTER_FILE}"):
        checkpoint.unlink()


def require_apple_silicon() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise UserError("This command needs a Mac with Apple silicon (M1 or later).")


def _load(name: str, adapter: Path | None = None) -> tuple[Any, Any]:
    require_apple_silicon()
    # Imported here so that other commands start fast and work without a GPU.
    from mlx_lm import load

    try:
        model, tokenizer = load(name, adapter_path=str(adapter) if adapter else None)[:2]
    except (OSError, ValueError) as error:
        raise UserError(
            f"Could not load the model {name}.\n"
            "Check the name in your settings file and your internet connection.\n"
            f"Details: {error}"
        ) from error
    return model, tokenizer
