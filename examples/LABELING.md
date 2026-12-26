# Sample dataset: labeling rules

The sample task sorts a quick to-do note into a list and a priority.

The 480 notes are in
[`src/tunelocal/sample/data.jsonl`](../src/tunelocal/sample/data.jsonl), and
`tunelocal init` copies them into your folder. They are **synthetic**: an AI
model wrote them. They contain no real notes or personal data, and any names
in them are made up.

## List: what is the note about?

| Label | Use it for |
|---|---|
| `shopping` | anything to buy |
| `home` | cleaning, cooking, repairs and garden |
| `health` | doctor, dentist, medicine, exercise and sleep |
| `admin` | bills, forms, documents, money and travel bookings |
| `people` | calls, visits, messages and plans with family and friends |

## Priority: when is it due?

| Label | Use it when the task |
|---|---|
| `high` | is overdue, or due today or tomorrow |
| `medium` | is due later this week, in the next few days, or on a named day such as Friday |
| `low` | has no deadline, or one further away than that |

## Tie-breakers

1. **The deadline decides, not the tone.** "I NEED NEW CURTAINS!!!" is `low`.
   "no drama, but the mortgage papers are due back tomorrow" is `high`.
   Words like "urgent" do not count without a date.
2. **Buying something is always `shopping`**, even if it is a gift or for the house.
3. **Calls and bookings follow their purpose.** Calling the dentist is `health`,
   calling the plumber is `home`, calling the bank is `admin`.
4. **If there are two tasks, label the one that is due first**, for both fields.

## How many of each

Every combination of list and priority has 32 notes: 5 lists × 3 priorities × 32 = 480.

## Known limitation

All the notes come from one source, so they share a writing style. A model that
scores well on them may do worse on notes written by someone else.
