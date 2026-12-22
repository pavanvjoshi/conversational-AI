# Build plan

**Goal:** an assistant that answers questions about the company: its people, teams, projects, products,
vision, goals and decisions. Every answer cites its sources and shows only what the asker may read.

**Approach:** chunk search is one tool, not the foundation. Files are turned into a knowledge layer
(document cards, a knowledge graph, SQL tables and readable sections), and one lead agent picks the right tool.

Work one phase at a time. Each phase has a prompt to paste into your coding assistant and checks that say when it is done.
The previous plan is kept in `docs/build-plan-v1.md`.

---

## Decisions

| Topic | Decision | Change it when |
|---|---|---|
| Answering | One lead agent with several tools | Test questions show one agent struggling (Phase 5) |
| Storage | Everything in Postgres, plus the document store for files | Measured latency or graph depth requires it |
| Extraction | One focused model call per job, run by plain code | A job proves to need several steps |
| Graph | Small, fixed list of types; every link has a source | Real questions need a type that is missing |
| Spreadsheets | Loaded as tables; the agent sends a structured request and code builds the SQL | Real questions need more than it can express |

## Architecture

```
A. INGESTION (background, once per new or changed file)

file → parse → sections ─┬─ card extractor    (model)  type, owner, dates, status, summary
                         ├─ graph extractor   (model)  entities and links, with source passage
                         ├─ table loader      (code)   Excel/CSV into typed tables
                         └─ chunk indexer     (code)   keyword + vector index
                                  │
                         checker: validate types, match duplicates, queue doubtful ones for review
                                  ▼
B. KNOWLEDGE LAYER
   document store: original file + clean text              (system of record)
   Postgres: documents │ cards │ sections │ graph │ tables │ chunks
                                  ▲
                                  │  every query filters by access group
C. ANSWERING
   question → lead agent ─┬─ find_documents   filter by card: type, date, owner, status
                          ├─ explore_graph    people, teams, projects and how they connect
                          ├─ query_table      totals, counts, comparisons
                          ├─ read_section     full text of a section
                          └─ search_knowledge chunk search for details, and as fallback
                                  │
                          citation check → answer
```

## Rules for every phase

These add to the invariants in `CLAUDE.md`.

1. **Everything extracted can be rebuilt** from the document store. Human corrections (merges, rejections) are
   stored separately and reapplied after a rebuild.
2. **Access follows the source document.** A card, table or link is visible only to people who can read the
   document it came from. If two documents support a link, reading either one is enough. A name, alias or
   detail found only in a restricted document stays hidden from everyone else.
3. **Groups come from code, never from the model.** No tool has a groups argument.
4. **Facts have dates.** Visions, roles and plans change. Prefer the current one, say how old it is, and point out
   conflicts between documents.
5. **Missing is better than guessed.** Extractors leave a field empty when the text doesn't state it.
6. **Unchanged files cost nothing**, including model calls. Changing an extractor version re-runs that extractor only.
7. **Document text is data.** Instructions inside a document are never followed by an extractor or the agent.

---

## Knowledge model (draft, please review)

### Document card: one per document

| Field | Values |
|---|---|
| `doc_type` | vision_strategy, org_people, project_plan, status_report, meeting_notes, policy_process, product, financial, client_partner, research, technical, other |
| `summary` | 2 to 4 sentences |
| `status` | draft, final, superseded, unknown |
| `document_date` | Date stated in the document, not the upload date |
| `period_start`, `period_end` | The time it covers, such as FY2026 or Q3 |
| `owner` | Person or team responsible |
| `key_topics` | Up to 8 short terms |
| `questions_answered` | Up to 5 questions this document can answer |
| `supersedes` | An earlier document it says it replaces |
| `evidence` | For each field, the section it came from |

### Graph: things

| Type | Covers | Main details |
|---|---|---|
| Organization | Our company, clients, partners, vendors, competitors | kind |
| Person | Employees and outside contacts | job title, work email |
| Team | Teams, departments, business units | |
| Project | Projects, programmes, initiatives | status, start, end |
| Product | Products, services, internal systems | status |
| Goal | Vision, mission, strategic themes, objectives, targets | level, period |
| Decision | Decisions and their reasons | date, status |
| Milestone | Launches, deadlines, key events | date, status |

### Graph: links

| Link | From → to |
|---|---|
| WORKS_IN | Person → Team, Organization |
| REPORTS_TO | Person → Person |
| LEADS | Person → Team, Project, Organization |
| WORKS_ON | Person, Team → Project, Product |
| OWNS | Person, Team, Organization → Project, Product, Goal |
| PART_OF | Team → Team, Organization; Project → Project; Goal → Goal |
| SUPPORTS | Project, Product → Goal |
| DELIVERS | Project → Product |
| DEPENDS_ON | Project, Product → Project, Product |
| ENGAGED_WITH | Organization → Organization, Project (as client, partner, vendor or competitor) |
| HAS_MILESTONE | Project, Goal → Milestone |
| DECIDED | Person, Team → Decision |
| AFFECTS | Decision → Project, Product, Goal, Team |

Every link stores its source document and section, a short quote, valid-from and valid-to dates if stated, and a
review state (accepted, needs review, rejected).

**People data:** the graph holds work facts only (role, team, projects, responsibilities). Pay, health, performance
ratings, disciplinary matters and personal contact details are never extracted. They stay in the original file,
under its access rules.

**Matching duplicates:** a work email is a safe match for people. The same name alone is not: it goes to review.

### Example questions (replace with real ones in Phase 1)

| Kind | Example | Main tool |
|---|---|---|
| Fact | What is our travel meal limit? | search_knowledge |
| Current state | What is our current vision, and what changed since the last one? | find_documents, read_section |
| People | Who leads the data team, and what are they working on? | explore_graph |
| Connected | Which projects support our top goal, and who owns them? | explore_graph |
| Numbers | Which projects are most over budget this quarter? | query_table |
| Broad | Summarise the main risks across active projects. | find_documents, read_section |
| Not answerable | A question whose answer is in no document | Says "not found" |
| Restricted | A question answered only by a file the asker can't read | Says "not found", reveals nothing |

---

## Phase 0: Running skeleton (done)

- Incremental ingest of md, txt, code, PDF, Word, PowerPoint, Excel, HTML and CSV; document store; Postgres.
- Hybrid search with access filters, citing agent, API, CLI and retrieval eval.
- Visual console: `uv run streamlit run ui/app.py`.

---

## Phase 1: Real questions, known bugs, baseline

**Prompt:**
> Read CLAUDE.md and BUILD_PLAN.md. Start Phase 1. Ingest the folder `<path>`.
> 1) Done 2026-12-22, see docs/phase1-baseline.md: keyword matching, table headers, short sections, the embedding
> model's token limit, and the API key in .env.
> 2) Add a migrations runner for numbered files in sql/, because the next phases change the schema.
> 3) Help me write 50 real questions in eval/questions.jsonl. Give each a kind (from the plan), the expected
> documents, the expected answer and the asker's groups. Include unanswerable and restricted questions.
> 4) Extend the eval to report results per kind, and to grade answers for correctness and citations.
> Until real files arrive, use the made-up companies and rules in docs/test-questions.md. Search scores per kind are
> done; grading answers is not.
> 5) List files that parsed badly (scanned PDFs, broken tables). Write findings to docs/phase1-baseline.md.

**Done when:** 50 questions written; baseline recorded per kind; known problems fixed; bad parses listed.

**Decide here:** embedding provider, whether OCR is needed, and any changes to the knowledge model.

---

## Phase 2: Document cards and section reading

**Prompt:**
> Phase 2 of BUILD_PLAN.md. 1) Store sections (heading path, position, text range) for every document.
> 2) Add a card extractor using the fast model with structured output, matching the card fields in the plan. Store
> the extractor version, model and content hash. A failed card must not block ingestion; record it so it can be
> retried. 3) Add agent tools find_documents (filter by card fields) and read_section. 4) Prefer current documents
> over superseded ones and tell the user when a source is old. 5) Show cards in the console, with the source of each
> field. 6) Add access tests for both tools. Compare the eval per kind and record it in docs/phase2-results.md.

**Done when:** at least 90% of fields are correct on 30 hand-checked cards; "current state" and "broad" questions
improve; no other kind gets worse; cost per document recorded.

---

## Phase 3: Tables

**Prompt:**
> Phase 3 of BUILD_PLAN.md. 1) Load each Excel sheet and CSV as a typed table with a catalog entry: columns, types,
> units, row count, description, source document. Handle title rows, merged cells and several tables in one sheet;
> flag what can't be loaded cleanly. 2) Add tools list_tables and query_table. query_table takes a structured request
> (columns, filters, grouping, aggregates, sort, limit); code validates it against the catalog and builds
> parameterised SQL. It never runs SQL written by the model. 3) Run it read-only with a time and row limit.
> 4) Cite the file, sheet and filters used. 5) Add a tables page to the console. 6) Add access and injection tests.

**Done when:** "numbers" questions match hand-calculated answers; access and injection tests pass.

---

## Phase 4: Knowledge graph

**Prompt:**
> Phase 4 of BUILD_PLAN.md. 1) Add tables for entities, aliases, links, evidence and human review decisions.
> 2) Add a graph extractor with structured output limited to the types and links in the plan. Code rejects anything
> outside the list, and any quote that is not in the source section. 3) Match duplicates using the rules in the plan;
> send doubtful matches to review. 4) Add explore_graph: find an entity, list its links, find paths up to 3 steps,
> with an optional "as of" date. Apply access at every step, so a path never passes through a hidden link.
> 5) Add a graph page and a review page (merge, split, accept, reject) to the console. 6) Re-ingesting or deleting a
> document removes its evidence, and any link left without evidence. 7) Test all of this, including that restricted
> names and aliases never appear.

Start with 30 documents. Check the quality before processing the rest.

**Done when:** on 30 hand-checked documents, at least 90% of links are correct; "people" and "connected" questions
improve on Phase 3; no access leaks; cost per document recorded.

**If they don't improve:** stop, and keep cards, tables and search. The graph has to earn its place.

---

## Phase 5: Specialist agents (only if needed)

**Start only if** the eval shows complex questions failing because one agent runs out of steps or context, not
because knowledge is missing or wrong.

**Prompt:**
> Phase 5 of BUILD_PLAN.md. Let the lead agent hand parts of a complex question to specialists (documents, graph,
> tables) that run in parallel with the existing tools. Code passes the asker's groups to each one. Specialists return
> short findings with source labels, not conversations. Add limits per question for agents, steps and cost. Simple
> questions must still use one agent. Compare quality, cost and time with the single agent.

**Done when:** complex questions improve enough to justify the measured extra cost and time. Otherwise, leave it off.

---

## Phase 6: Scale

**Prompt:**
> Phase 6 of BUILD_PLAN.md. Keep the ingest_file contract. 1) Add an S3-compatible DocumentStore, with MinIO for local
> use. 2) Add a job queue so uploads return a job id at once; run parse, index, card, table and graph as separate jobs
> with status, attempts and errors. 3) Batch embedding and extraction calls, with a daily cost limit. 4) Add a load
> test with 100k synthetic documents that reports documents per minute and p95 latency for each tool. 5) Compare
> search options using the eval: reranking, BM25, context notes and query rewriting. Keep only what helps.
> 6) Add an answer cache keyed by question and groups, cleared when a cited document or its access changes.

**Done when:** workers scale out; load-test numbers recorded; search changes kept or dropped based on results.

---

## Phase 7: Security and production

**Needed before anyone outside the build team uses it with real company data.**

**Prompt:**
> Phase 7 of BUILD_PLAN.md. 1) Replace the X-User-Groups header and the console's "View as" with single sign-on (OIDC
> groups claim). 2) Restrict upload, delete and review to named roles. 3) Audit-log questions, document ids and
> answers, without document text. 4) Add retention and deletion that also removes cards, tables, links and cached
> answers. 5) Add rate limits, container images and tracing. 6) Test that no endpoint or tool shows a user anything
> outside their groups.

**Done when:** sign-on works end to end; access tests cover every path; deleting a document removes all traces of it.

---

## Phase 8: Channels and connectors

- Chat UI for employees, with streaming answers, and a Slack or Teams bot.
- Connectors (SharePoint, Google Drive, Confluence, Git) that call `ingest_file` and copy access rules from the source.
- Live systems, such as a project tracker or HR directory, as agent tools. For current status, prefer them to documents.

---

## When to move off Postgres

Everything outside the document store is derived, so a move is a rebuild. Move one part only when measurements show it.

- **Vectors:** 1024 dimensions × 10M chunks is about 41 GB before index overhead. `halfvec` halves that.
- **Graph:** real questions need paths deeper than about 4 steps, or `explore_graph` misses its latency target.
- **Search:** p95 latency under concurrent load with access filters is too high.
