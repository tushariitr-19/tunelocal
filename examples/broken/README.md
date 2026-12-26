# Deliberately broken datasets

Try these with `tunelocal check` to see how problems are reported.

| File | What is wrong with it |
|---|---|
| `errors.jsonl` | invalid JSON, missing, empty and non-text fields, and one prompt with two different answers |
| `warnings.jsonl` | a repeat, a very long example, uneven labels and too few examples |
| `json-list.json` | one JSON list instead of one example per line |
