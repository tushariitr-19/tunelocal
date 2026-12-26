# tunelocal

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat&logo=python&logoColor=white)](https://www.python.org)
[![Platform](https://img.shields.io/badge/Mac-Apple%20silicon-555555?style=flat&logo=apple&logoColor=white)](#requirements)
[![Built on mlx-lm](https://img.shields.io/badge/Built%20on-mlx--lm-FF6F00?style=flat)](https://github.com/ml-explore/mlx-lm)
[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-yellow.svg)](LICENSE)

**Teach a small LLM your own rules, on your own Mac, and find out if it really worked.**

Small models often ignore your rules, even when you spell them out. Fine-tuning can fix that, but a few good-looking answers don't prove it worked. `tunelocal` trains the model on your examples, then tests it against the original on examples set aside from the start.

On the sample task, fully correct answers went from **44% to 95%** after about 5 minutes of training on a MacBook Air. No cloud, no API keys, and your data stays on your machine.

---

## How it works

![Architecture](docs/architecture/architecture.svg)

You bring examples of the answers you want. Each step is one command:

1. **`check`** finds problems in your examples and says how to fix them.
2. **`baseline`** scores the original model, so you know if fine-tuning is worth it.
3. **`train`** teaches the model from 60% of your examples. It uses [LoRA](https://arxiv.org/abs/2106.09685), which leaves the original model unchanged and trains a small add-on. The version that does best on the validation examples is kept.
4. **`compare`** gives both models the same instructions and the same unseen test. The verdict is better, worse or too close to call, and you see the mistakes too.
5. **`chat`** lets you try the tuned model on your own input.

The test examples are set aside from the start and only used in `compare`. Near-identical examples are kept in the same set, so the test isn't just a repeat of the training. [Read more about each step](docs/how-it-works.md).

---

## Results

The sample task sorts a quick to-do note into a list and a priority. The rule to learn: the **deadline** decides the priority, not the tone. "I NEED NEW CURTAINS!!!" has no deadline, so it is `low`.

![Results on 96 unseen notes: fully correct answers went from 44% to 95%](docs/images/results.svg)

Both models got the same written rules and the same 96 notes, which were not used for training or for choosing the best version. The tuned model had practiced on 288 others.

| | Original | Tuned |
|---|---|---|
| Valid JSON | 96 (100%) | 96 (100%) |
| List correct | 72 (75%) | 91 (95%) |
| Priority correct | 51 (53%) | 96 (100%) |
| **Fully correct** | **42 (44%)** | **91 (95%)** |

Tuning fixed 49 answers and broke none.

### Before and after

A few of those 96 notes, picked to show both wins and misses:

| Note | Original | Tuned | |
|---|---|---|---|
| THIS KITCHEN IS HORRIBLE, we need to redo it | home, high | home, low | ✓ |
| need printer ink today or I can't print the tickets | home, high | shopping, high | ✓ |
| defrost the chicken tonight for tomorrow | home, low | home, high | ✓ |
| climbing with the club on Thursday | people, high | people, medium | ✗ expected health |
| Birthday card for grandad, his party is on Friday. | people, high | people, medium | ✗ expected shopping |

### With slang and typos

Five extra notes, written to be messier than the sample data and typed into `tunelocal chat`. This is a quick check, not a score. The last answer is wrong: a task for Saturday should be `medium`.

```text
> omg the kitchen looks like a bomb went off, someone do something
{"list": "home", "priority": "low"}

> btw the landlord wants the signed papers back tmrw
{"list": "admin", "priority": "high"}

> dentst appt on thurs
{"list": "health", "priority": "medium"}

> get dad a scarf for his birthday, its months away
{"list": "shopping", "priority": "low"}

> would be great to see the lads again, maybe dinner this sat
{"list": "people", "priority": "high"}
```

---

## Quick start

You need [uv](https://docs.astral.sh/uv/getting-started/installation/) and a Mac with Apple silicon.

```bash
uv tool install git+https://github.com/tushariitr-19/tunelocal
```

If your terminal then says `command not found: tunelocal`, run `uv tool update-shell` and open a new terminal.

Create a folder with the sample data and a settings file:

```bash
tunelocal init my-project
cd my-project
```

Then go through the steps:

```bash
tunelocal check data.jsonl      # find problems in the data
tunelocal baseline data.jsonl   # score the original model
tunelocal train data.jsonl      # fine-tune it
tunelocal compare               # test both models on unseen examples
tunelocal chat                  # try the tuned model yourself
```

You don't need to download a model yourself. The first time you run `baseline` or `train`, the base model (about 0.9 GB) is downloaded from Hugging Face and stored on your Mac. Later runs reuse it.

Every run is saved in its own folder under `runs/`, and nothing is overwritten.

---

## Use your own data

Write one example per line in a `.jsonl` file, with what you would ask and the answer you want:

```json
{"prompt": "pay rent today", "completion": "{\"list\": \"admin\", \"priority\": \"high\"}"}
```

Then describe the task in `tunelocal.toml`, including every label you allow, and run the same steps. Aim for a few hundred varied examples. Answers can be JSON, a single label or plain text. See [the data format guide](docs/data-format.md).

**Good fits:** sorting, tagging, extracting fields, or always answering in a certain format or style.

**Bad fit:** teaching facts or documents. Fine-tuning teaches *behavior*, and it is not a reliable way to add knowledge. For that, use retrieval (RAG), where the model looks things up in your documents.

---

## Settings

Everything lives in `tunelocal.toml`, next to your data. Command-line options override it.

| Setting | Option | Default | Purpose |
|---|---|---|---|
| `model` | `--model` | Qwen2.5 1.5B Instruct, 4-bit | Model to fine-tune, from Hugging Face |
| `instructions` | | *(sample task)* | Sent with every example, to both models |
| `passes` | `--passes` | `3` | Times to go through the training examples |
| `learning_rate` | `--learning-rate` | `0.0001` | How big each learning step is |
| `batch_size` | `--batch-size` | `4` | Examples studied per step |
| `save_memory` | `--save-memory` | `false` | Slower, but uses less memory |

The last four go under `[training]`.

---

## Requirements

- A Mac with Apple silicon (M1 or later)
- Python 3.11 or later, which uv installs for you if needed

| Mac | Status |
|---|---|
| MacBook Air M5, 24 GB | Tested. Training peaked at 4.4 GB of memory. |
| 16 GB | Not tested. The defaults should fit. |
| 8 GB | Not tested. Start with `--batch-size 1 --save-memory`. |

If you try another Mac, please [open an issue](https://github.com/tushariitr-19/tunelocal/issues) with how it went.

---

## Limitations

- **The sample data is synthetic.** An AI model wrote all 480 notes, so they share a style. Expect lower scores on notes written by other people.
- **The result is for one narrow task.** The model learned these rules. It did not get smarter in general.
- **96 test examples is a small test.** Each one is worth about 1 percentage point. 100% on priority means no mistakes in this test, not that it never makes them.
- **Free-text answers need your judgment.** For answers that are not JSON, only identical text counts as correct.
- **Apple silicon only.**

---

## Privacy

`tunelocal` has no telemetry. It only goes online through Hugging Face, to download the model and check for a newer version of it. Your examples are never uploaded. Once the model is downloaded, you can work offline by setting `HF_HUB_OFFLINE=1`.

---

## Documentation

- [Data format](docs/data-format.md)
- [How it works](docs/how-it-works.md)
- [Troubleshooting](docs/troubleshooting.md)
- [Labeling rules for the sample data](examples/LABELING.md)
- [Contributing](CONTRIBUTING.md)

---

## License

Apache 2.0, see [LICENSE](LICENSE). Models you download have their own licenses.

---

## Acknowledgements

- [mlx-lm](https://github.com/ml-explore/mlx-lm) by Apple does the training and text generation. `tunelocal` is a layer on top of it.
- [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) by the Qwen team is the default model (Apache 2.0), in the [4-bit version](https://huggingface.co/mlx-community/Qwen2.5-1.5B-Instruct-4bit) from the MLX community.
- [LoRA](https://arxiv.org/abs/2106.09685) is the fine-tuning method.
