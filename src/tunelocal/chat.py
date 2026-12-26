"""Talk to a tuned model in the terminal."""

import readline  # noqa: F401 (makes the arrow keys work in input())

from tunelocal.backend import Model

EXIT_WORDS = {"exit", "quit"}


def chat(model: Model, instructions: str) -> None:
    """Answer each message on its own until the user leaves.

    Earlier messages are not passed on, because the model was trained on single examples.
    """
    print("\nType a message and press Enter. Type exit or press Ctrl+D to leave.")
    print("Each message is answered on its own, and nothing is saved.\n")
    while True:
        try:
            message = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if message.lower() in EXIT_WORDS:
            return
        if message:
            print(f"{model.answer(instructions, message).strip()}\n")
