# Contributing

Issues and pull requests are welcome. For larger changes, please open an issue first.

## Setup

You need [uv](https://docs.astral.sh/uv/getting-started/installation/).

```bash
git clone https://github.com/tushariitr-19/tunelocal
cd tunelocal
uv sync
uv run tunelocal --help
```

## Checks

Please run these before opening a pull request:

```bash
uv run pytest
uv run ruff check .
uv run ruff format --check .
uv run mypy
```

The tests take about a second. They use a fake model, so they need no download and no GPU. If you change `backend.py`, also try a real `tunelocal train` on a Mac.

## Where things are

| File in `src/tunelocal/` | Job |
|---|---|
| `cli.py` | defines the commands and options |
| `commands.py` | the steps of each command |
| `config.py` | reads the settings file |
| `data.py` | reads and checks the dataset |
| `split.py` | divides it into training, validation and test sets |
| `backend.py` | the only file that talks to mlx-lm |
| `train.py` | runs training and picks the best version |
| `evaluate.py` | scores answers |
| `compare.py` | compares two models and decides the verdict |
| `chat.py` | the chat loop |
| `runs.py` | saves and loads runs |
| `report.py` | prints results |
| `init.py`, `sample/` | the starter files |
| `errors.py` | errors shown as plain messages |

## Guidelines

- Keep the comparison fair. Never use the test set to make a decision.
- Error messages should say what to do next.
- Keep dependencies few.
- Add a test for each change in behavior.
