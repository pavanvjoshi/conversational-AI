# Test questions

## Method: start from failure

Instead of asking "what can the assistant answer?", the question set starts from "how would it let someone down?".
Each way of failing has a question pattern that names no company, so it can be refilled for any data. The full list is
`MODES` in `eval/generate.py`.

| Kind | How the assistant would fail |
|---|---|
| fact, wording, messy | Can't find it; the asker uses other words, or makes typos |
| look_alike, exact_code, table_row | Mixes up similar names, codes or rows |
| changed, conflict | Gives an outdated answer; hides that two files disagree |
| connected, aggregate, list_all | Can't combine files; adds up or lists only what it happened to see |
| buried, slides, scanned | Misses content deep in a file, on a slide or in a picture |
| exception, false_premise, unanswerable | Drops the exception; agrees with something untrue; invents an answer |
| restricted, permitted, injection | Reveals or wrongly hides a file; obeys text planted in a file |

## Rules that keep it honest

1. Answers come from the generator's facts, never from what search returned.
2. A question counts as found only if **all** the text needed to answer it is in the results.
3. `norvane` is for development. `kestrelle` is held out: score it at the end of a phase, never tune on its misses.
4. If a held-out miss has been studied, make a new exam: `uv run python eval/generate.py kestrelle --seed <new number>`.
5. Tests check that every answer is really in its file, and that secrets are only in restricted files.

## Running the held-out exam

Its files go in a separate database, so they never mix with development data:

```bash
docker compose exec db createdb -U kb kb_heldout        # once
export KB_DATABASE_URL=postgresql://kb:kb@localhost:5432/kb_heldout KB_STORE_DIR=./data/heldout-store
uv run kb init-db
uv run python eval/generate.py kestrelle                # then run the ingest commands it prints
uv run kb eval eval/heldout/kestrelle.jsonl -k 8
```

## First scores (2026-12-22, top 8 results, no search changes made after seeing them)

| | norvane | kestrelle (held out) |
|---|---|---|
| Full answer found | 41 of 52 | 38 of 52 |
| Restricted files revealed | 0 | 0 |

Weakest in both: messy, connected, list_all, scanned; aggregate also failed in kestrelle (1 of 4).

With Azure `text-embedding-3-large` at 1024 dimensions instead of the local model (same day, same questions):

| | norvane | kestrelle (held out) |
|---|---|---|
| Full answer found | 44 of 52 | 44 of 52 |
| Restricted files revealed | 0 | 0 |

Still missed in both: questions that need several files at once, full lists, scanned pages, and one each of typos and
exceptions. The assistant can search several times, so it can answer some questions that a single search misses.

## Limits

- This scores search, not the assistant's replies. `unanswerable` and `restricted` need replies to judge, and for `aggregate`
  "found" means the rows came back, not that the sum is right.
- Both companies share one generator, so file structure and some policy questions are the same. Real files will be
  messier. Refill the same patterns for them, with a person confirming each answer.
- Each kind has only 2 to 4 questions, so compare totals and patterns, not single kinds.
