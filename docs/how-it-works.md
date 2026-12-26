# How it works

## 1. Splitting the data

Repeated examples are removed first. The rest are divided at random into three sets:

| Set | Share | Used for |
|---|---|---|
| Training | 60% | what the model learns from |
| Validation | 20% | the baseline score, and choosing the best version during training |
| Test | 20% | the final comparison only |

The same data always gives the same split. Prompts that share at least 60% of their words stay in the same set. Otherwise the model could see almost the same example in training and in the test.

## 2. Measuring the original model

`tunelocal baseline` scores the original model on the validation set. If it already does well, you may not need to fine-tune at all. The test set stays untouched, so you can still change your task or settings after seeing this score.

## 3. Training

`tunelocal train` uses LoRA through [mlx-lm](https://github.com/ml-explore/mlx-lm). The original model is not changed. A small set of extra weights, called an adapter, is trained on top of it. The model is only trained to produce your answers, not to predict the prompts.

Two numbers show how it is going. Lower is better for both:

- **Training loss** is how wrong the model is on the examples it learns from.
- **Validation loss** is how wrong it is on examples it does not learn from.

If training loss keeps falling while validation loss rises, the model has started to memorize. This is called overfitting. `tunelocal` checks the validation loss about 12 times during training and keeps the version where it was lowest, even if that was not the last one.

mlx-lm measures the validation loss just before a training step and saves the adapter just after it, so the saved version is one step ahead of the number shown for it.

## 4. Comparing

`tunelocal compare` gives both models the test set, with the same instructions. Both always pick their most likely answer, so there is no randomness in the replies.

- **Valid JSON** counts answers that can be read as a JSON object. A Markdown code block around the JSON is accepted from both models.
- **Field scores** count how often each field was right.
- **Fully correct** means every field was right and nothing was added. Spacing and field order do not matter.

### The verdict

Only examples where exactly one of the two models was right say anything about which is better. The verdict uses an exact McNemar test on those: if both models were equally good, how likely is a difference at least this big? Below 5%, the tuned model is called better or worse. Otherwise the result is too close to call.

### Keeping it honest

The test only means something the first time. If you change settings after seeing the result and test again, you are slowly fitting to the test set. Use the validation scores from `baseline` and `train` to make changes, and run `compare` once you are done.

## What gets saved

Each run has its own folder under `runs/`, next to your data:

| File | Contents |
|---|---|
| `config.json` | the settings used |
| `split/` | the exact examples in each set |
| `training-data/` | the examples in the format mlx-lm needs |
| `adapter/` | the trained adapter |
| `training.json` | losses, peak memory and the step that was kept |
| `scores.json`, `answers.jsonl` | validation scores and every answer |
| `comparison.json`, `answers.jsonl` | final test scores and every answer from both models |

These files contain your examples, so be careful about sharing them.
