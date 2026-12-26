# Troubleshooting

## `command not found: tunelocal`

Your terminal doesn't know where uv puts installed tools. Run this once, then open a new terminal:

```bash
uv tool update-shell
```

## The Mac becomes slow or runs out of memory

Close other apps, then lower the memory use:

```bash
tunelocal train data.jsonl --batch-size 1 --save-memory
```

If that is not enough, choose a smaller model with `--model`, or shorten your longest examples.

## Training became unstable

The learning steps were too big. Try a tenth of the current value:

```bash
tunelocal train data.jsonl --learning-rate 0.00001
```

## The validation loss jumps around

Small bumps are normal, and the best version is kept anyway. For large jumps, lower `learning_rate`. With few examples the number is noisy, so more data also helps.

## The tuned model is not better

- **Check the baseline.** If the original model was already good, there was little to gain.
- **Look at the wrong answers** in `answers.jsonl`. They often show labels that are inconsistent or unclear.
- **Add more varied examples**, especially for the labels it gets wrong.
- **Check your instructions.** They should name every label and say what it means.

Make these decisions from the validation scores, not from the final test.

## The model could not be loaded

- Check the name on [Hugging Face](https://huggingface.co/mlx-community). Models from `mlx-community` are already in the right format.
- Check your internet connection. The model is downloaded the first time.
- Some models need you to log in and accept their license on Hugging Face first.

## No finished training run

`compare` and `chat` need the folder that holds your data and `runs/`, not the data file:

```bash
tunelocal compare my-project
```

## Where is the model stored?

In the Hugging Face cache, normally `~/.cache/huggingface`. You can delete it to free space, and it will be downloaded again when needed.

## Something else

Please [open an issue](https://github.com/tushariitr-19/tunelocal/issues) with the command you ran, the full output and your Mac model. Remove any private data first.
