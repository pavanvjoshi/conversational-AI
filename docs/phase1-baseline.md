# Phase 1: known problems fixed (2026-12-22)

Measured on a temporary synthetic benchmark (20 look-alike project files, a 600-row table, a long text file without
headings; 50 questions), scoring whether the **answer text** is in the top 5 chunks. Embeddings: local bge-small.
These numbers show the bugs are fixed. They do not predict quality on real files; that needs the 50 real questions.

| | Before | After |
|---|---|---|
| `kb eval` on the 8 sample questions, hit rate / MRR | 1.00 / 1.00 | 1.00 / 1.00 |
| Table row questions answered | 1 of 10 | 8 of 10 |
| Long text questions answered | 9 of 10 | 10 of 10 |
| Fact and code questions answered | 30 of 30 | 30 of 30 |
| Questions where keyword search contributed | 1 of 50 | 50 of 50 |
| Chunks longer than the embedding model reads (512 tokens) | 7 | 0 |
| Chunks under 30 tokens | 64 | 0 |

On a larger sample of 60 table rows after the fixes, 59 were in the top 5 and all 60 in the top 8 (the agent's default).

## Notes

- Matching any word alone lowered fact-question MRR from 1.00 to 0.78. Normalising the keyword rank by chunk length
  restored it to 1.00.
- Keyword ranking has no notion of rare words (Postgres limitation), and matching any word ranks more rows, so watch
  its latency at scale. BM25 is compared in Phase 6.
- Documents ingested before this date need `kb reindex --rechunk` once.

## Still to do in Phase 1

Migrations runner, 50 real questions, eval per kind with graded answers, and a list of badly parsed files.
