"""The only module that talks to mlx-lm."""

import platform
import sys
from typing import Any, Protocol

from tunelocal.errors import UserError

MAX_ANSWER_TOKENS = 512


class Model(Protocol):
    def answer(self, instructions: str, prompt: str) -> str:
        """Answer the prompt. The same input always gives the same output."""
        ...


class MlxModel:
    def __init__(self, model: Any, tokenizer: Any) -> None:
        self._model = model
        self._tokenizer = tokenizer

    def answer(self, instructions: str, prompt: str) -> str:
        from mlx_lm import generate

        messages = [
            {"role": "system", "content": instructions},
            {"role": "user", "content": prompt},
        ]
        tokens = self._tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        # Without a sampler, mlx-lm always picks the most likely next token.
        return generate(self._model, self._tokenizer, tokens, max_tokens=MAX_ANSWER_TOKENS)


def load_model(name: str) -> Model:
    """Load a model from a local folder or from Hugging Face, downloading it on first use."""
    require_apple_silicon()
    # Imported here so that other commands start fast and work without a GPU.
    from mlx_lm import load

    try:
        model, tokenizer = load(name)[:2]
    except (OSError, ValueError) as error:
        raise UserError(
            f"Could not load the model {name}.\n"
            "Check the name in your settings file and your internet connection.\n"
            f"Details: {error}"
        ) from error
    return MlxModel(model, tokenizer)


def require_apple_silicon() -> None:
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise UserError("This command needs a Mac with Apple silicon (M1 or later).")
