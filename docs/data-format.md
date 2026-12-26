# Data format

A dataset is a `.jsonl` file: a text file with one JSON object per line. Each line is one example.

```json
{"prompt": "call my sister this week", "completion": "{\"list\": \"people\", \"priority\": \"medium\"}"}
```

| Field | What to put in it |
|---|---|
| `prompt` | what you would send to the model |
| `completion` | exactly the answer you want back |

Both must be text and cannot be empty. Other fields are ignored.

## Kinds of answers

**JSON** gives you the most detailed scores, one for each field. The answer must be text, so the quotes inside it are escaped, as above. In Python, `json.dumps` does this for you:

```python
import json

answer = {"list": "people", "priority": "medium"}
line = json.dumps({"prompt": "call my sister this week", "completion": json.dumps(answer)})
```

**A single label**, such as `spam`, is scored by exact match.

**Free text** is also scored by exact match, which is very strict: a good answer in different words counts as wrong. Read the example answers from `tunelocal compare` and judge them yourself.

## Instructions

Describe the task in `instructions` in `tunelocal.toml`. The same text is sent with every example, to both the original and the tuned model. Name every label you allow and what it means. If you leave something out, the original model cannot know it, and the comparison is unfair.

## Tips for good data

- **Write your labeling rules first.** Inconsistent labels teach the model to be inconsistent. The [rules for the sample data](../examples/LABELING.md) are an example.
- **Aim for a few hundred examples.** `tunelocal check` warns below 100.
- **Cover every label**, with a similar number of examples for each.
- **Vary the wording.** Use the slang, typos and lengths you expect in real use.
- **Leave out private data.** A model can repeat things it was trained on.

## Checking your data

```bash
tunelocal check data.jsonl
```

Errors must be fixed before training. Warnings are advice.

| Problem | Kind |
|---|---|
| Invalid JSON, or a line that is not a JSON object | error |
| A field that is missing, empty or not text | error |
| The same prompt with different answers | error |
| Repeated examples | warning |
| Very long examples (length is estimated) | warning |
| One label at least 5 times as common as another | warning |
| Fewer than 100 examples | warning |

To see what each message looks like, try the [deliberately broken files](../examples/broken/README.md).
