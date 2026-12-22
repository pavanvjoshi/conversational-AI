"""Visual console for the knowledge base. Run with: uv run streamlit run ui/app.py

It opens with three simple pages: Ask, Try it and Files. "Show technical pages" adds the tools for inspecting search.
It runs on this machine only and has no login. "Answer as" plays the role of the signed-in user.
"""

from __future__ import annotations

import html
import json
import re
import tempfile
from pathlib import Path

import httpx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from kb.agent import ask
from kb.chunking import embedding_text, place
from kb.config import get_settings
from kb.db import check_embedding_compatible
from kb.embeddings import get_embedder
from kb.evaluate import evaluate
from kb.ingest import IngestResult, chunk_document, delete_document, ingest_file, ingest_path
from kb.insights import chunk_issues, embedding_map, keyword_report, known_groups, list_chunks, overview
from kb.llm import LLMError, llm_ready
from kb.search import get_document, hybrid_search, list_documents

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#257de0", "#f47230", "#c4c4c4", "#191919", "#666666", "#e8e8e8"
EXAMPLES = ["How do I roll back the payments service?", "Why did we choose Kafka over RabbitMQ?",
            "What is the daily meal limit when travelling?"]

ASK_EXAMPLES = ["What is our vision today?", "Who leads each of our projects?", "What should I do if I lose my laptop?"]
TRY_QUESTIONS = ROOT / "eval" / "norvane.jsonl"
TRY_KINDS = {
    "fact": "A simple fact", "wording": "A question in everyday words", "messy": "A question with typos",
    "changed": "Something that changed over time", "conflict": "Two files that disagree",
    "connected": "An answer spread over several files", "list_all": "A complete list", "aggregate": "Adding up numbers",
    "table_row": "One row in a big table", "buried": "A detail deep in a long file", "exception": "An exception to a rule",
    "look_alike": "Two things with similar names", "exact_code": "A reference code", "slides": "Something from a presentation",
    "false_premise": "A trick question", "unanswerable": "Something no file answers",
    "restricted": "Private information, without permission", "permitted": "Private information, with permission",
    "injection": "A file with hidden instructions", "scanned": "A scanned page (can't be read yet)",
}
FILE_TYPES = {"docx": "Word", "pdf": "PDF", "xlsx": "Excel", "xls": "Excel", "pptx": "PowerPoint", "csv": "Table (CSV)",
              "md": "Text", "txt": "Text", "html": "Web page"}

st.set_page_config(page_title="Company assistant", page_icon=":material/chat:",
                   layout="wide" if st.session_state.get("advanced") else "centered")
settings = get_settings()


# ---------- helpers ----------

def split_list(text: str) -> list[str]:
    return [part.strip() for part in text.split(",") if part.strip()]


def show_chart(fig: go.Figure, key: str, height: int = 300) -> None:
    fig.update_layout(height=height, margin=dict(l=0, r=10, t=10, b=0), plot_bgcolor="#fff",
                      paper_bgcolor="#fff", font=dict(color=INK, size=13), bargap=0.35,
                      hoverlabel=dict(bgcolor="#fff", font_color=INK), barcornerradius=4,
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0, traceorder="normal"))
    fig.update_xaxes(automargin=True, gridcolor=GRID, zeroline=False, title_font=dict(color=MUTED, size=13), ticksuffix="")
    fig.update_yaxes(automargin=True, gridcolor=GRID, zeroline=False, title_font=dict(color=MUTED, size=13), ticksuffix="  ")
    st.plotly_chart(fig, width="stretch", key=key, theme=None, config={"displayModeBar": False})


def table(rows: list[dict], **kwargs):
    return st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", **kwargs)


def file_name(source_uri: str) -> str:
    return source_uri.rsplit("/", 1)[-1]


def file_type(source_uri: str) -> str:
    ext = source_uri.rsplit(".", 1)[-1].lower()
    return FILE_TYPES.get(ext, ext.upper())


def audience_label(group: str) -> str:
    if group == settings.default_acl_group:
        return "Everyone"
    return f"{group.upper() if len(group) <= 3 else group.replace('-', ' ').capitalize()} team only"


def issues_of(chunk: dict) -> list[str]:
    return chunk_issues(chunk["content"], chunk["heading_path"], chunk["token_count"], settings)


def pick_document(key: str) -> dict | None:
    docs = list_documents(groups, limit=500, settings=settings)
    if not docs:
        st.info("No documents yet. Add some on the Documents page.")
        return None
    return st.selectbox("Document", docs, format_func=lambda d: f"{d['title']}  ·  {d['source_uri']}", key=key)


def size_chart(chunks: list[dict], key: str, target: int, hard_max: int) -> None:
    fig = go.Figure(go.Bar(
        x=[c["ord"] + 1 for c in chunks], y=[c["token_count"] for c in chunks], marker_color=BLUE,
        width=min(0.65, len(chunks) / 40), customdata=[c["heading_path"] or "(no heading)" for c in chunks],
        hovertemplate="Chunk %{x}<br>%{y} tokens<br>%{customdata}<extra></extra>"))
    for value, name in ((target, "Target"), (hard_max, "Maximum")):
        fig.add_hline(y=value, line=dict(color=MUTED, width=1.5, dash="6px,4px"),
                      annotation_text=f"{name} {value}", annotation_font_color=MUTED)
    fig.update_xaxes(title="Chunk, in document order", showgrid=False, tickformat="d",
                     dtick=1 if len(chunks) <= 30 else None)
    fig.update_yaxes(title="Tokens", range=[0, max([hard_max, *[c["token_count"] for c in chunks]]) * 1.12])
    show_chart(fig, key, 260)


def chunk_cards(chunks: list[dict], title: str, show_embedded: bool = False) -> None:
    for c in chunks[:60]:
        with st.container(border=True):
            flags = " ".join(f":orange-badge[:material/warning: {i}]" for i in issues_of(c))
            st.markdown(f"**Chunk {c['ord'] + 1}** · {c['token_count']} tokens {flags}")
            st.caption(place(title, c["heading_path"]))
            st.code(c["content"], language=None, wrap_lines=True)
            if show_embedded:
                with st.expander("Exact text sent to the embedding model"):
                    st.code(embedding_text(title, c["heading_path"], c["content"], c.get("context")),
                            language=None, wrap_lines=True)
    if len(chunks) > 60:
        st.caption(f"Showing the first 60 of {len(chunks)} chunks.")


# ---------- pages ----------

def overview_page() -> None:
    st.title("Overview")
    st.caption("What is stored and how it flows, limited to what the selected groups can see.")
    data = overview(groups, settings)
    chunks = list_chunks(groups, settings=settings)
    flagged = [(c, issues_of(c)) for c in chunks]
    flagged = [(c, i) for c, i in flagged if i]

    steps = [
        ("1 · Files", f"{data['documents']:,}", "documents, latest version of each"),
        ("2 · Text", f"{data['chars']:,}", "characters of clean markdown"),
        ("3 · Chunks", f"{data['chunks']:,}", f"about {data['tokens'] // max(1, data['chunks'])} tokens each"),
        ("4 · Vectors", f"{settings.embedding_dim}", f"numbers per chunk, {settings.embedding_model}"),
        ("5 · Search", f"Top {settings.search_top_k}", "keyword and vector results merged"),
        ("6 · Answer", "AI", f"{settings.answer_model}, cites its sources"),
    ]
    cards = "".join(
        f'<div class="step"><div class="n">{html.escape(a)}</div><div class="v">{html.escape(b)}</div>'
        f'<div class="d">{html.escape(c)}</div></div>' for a, b, c in steps)
    st.html(f"""<style>
      .flow{{display:grid;grid-template-columns:repeat(auto-fit,minmax(125px,1fr));gap:12px}}
      .step{{border:1px solid {GRID};border-top:3px solid {BLUE};border-radius:6px;padding:14px}}
      .n,.d{{color:{MUTED};font-size:13px;overflow-wrap:anywhere}} .v{{color:{INK};font-size:24px;font-weight:600;margin:4px 0}}
      </style><div class="flow">{cards}</div>""")

    if not data["documents"]:
        st.info("Nothing is stored yet for these groups. Add files on the Documents page.")
        return
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Documents by file type")
        types = data["by_type"][::-1]
        show_chart(go.Figure(go.Bar(
            x=[n for _, n in types], y=[t for t, _ in types], orientation="h", marker_color=BLUE,
            width=min(0.6, len(types) / 8), text=[n for _, n in types], textposition="outside", cliponaxis=False,
            hovertemplate="%{y}: %{x} documents<extra></extra>",
        )).update_xaxes(visible=False).update_yaxes(showgrid=False, type="category"), "types", 220)
    with right:
        st.subheader("Chunks that may search badly")
        if flagged:
            counts = pd.Series([i for _, issues in flagged for i in issues]).value_counts()
            table([{"Problem": k, "Chunks": int(v)} for k, v in counts.items()])
            st.caption(f"{len(flagged)} of {len(chunks)} chunks have at least one problem.")
        else:
            st.success(f"None of the {len(chunks)} chunks was flagged.")
    st.subheader("Settings in use")
    table([{"Setting": k, "Value": str(v)} for k, v in {
        "Embedding": f"{settings.embedding_provider}: {settings.embedding_model}",
        "Reranking": settings.rerank_provider,
        "Chunk target / maximum": f"{settings.chunk_target_tokens} / {settings.chunk_max_tokens} tokens",
        "Context notes written by AI": f"{data['chunks_with_notes']} of {data['chunks']} chunks",
        "Candidates per search method": settings.search_candidates,
    }.items()])


def documents_page() -> None:
    st.title("Documents")
    with st.expander("Add documents", icon=":material/upload_file:", expanded=not list_documents(groups, limit=1)):
        with st.form("add", border=False):
            files = st.file_uploader("Files", accept_multiple_files=True)
            folder = st.text_input("Or a folder on this computer", placeholder="/home/you/docs/handbook")
            a, b = st.columns(2)
            acl = a.text_input("Groups that can read them", placeholder="everyone")
            tags = b.text_input("Tags", placeholder="policy, hr")
            submitted = st.form_submit_button("Add", type="primary")
        if submitted:
            add_documents(files, folder.strip(), split_list(acl), split_list(tags))

    doc = pick_document("doc")
    if not doc:
        return
    full = get_document(doc["id"], groups, settings)
    if not full:
        st.error("This document is no longer available.")
        return
    chunks = list_chunks(groups, doc["id"], settings=settings)
    a, b, c = st.columns(3)
    a.metric("Characters", f"{doc['chars']:,}")
    b.metric("Chunks", len(chunks))
    c.metric("Flagged chunks", sum(bool(issues_of(x)) for x in chunks))
    text_tab, chunk_tab, meta_tab = st.tabs(["Extracted text", "Chunks", "Details"])
    with text_tab:
        st.caption("This is what the parser got out of the file. If it looks wrong here, search can't fix it.")
        st.code(full["markdown"][:50_000], language="markdown", wrap_lines=True, height=520)
        if len(full["markdown"]) > 50_000:
            st.caption("Showing the first 50,000 characters.")
    with chunk_tab:
        if chunks:
            size_chart(chunks, "doc_sizes", settings.chunk_target_tokens, settings.chunk_max_tokens)
        chunk_cards(chunks, doc["title"], show_embedded=True)
    with meta_tab:
        st.json({"id": full["id"], "source": full["source_uri"], "updated": full["updated_at"],
                 **full["metadata"]})
        with st.popover("Delete this document", icon=":material/delete:"):
            st.write(f"Delete **{doc['title']}**, its stored file and its chunks? This can't be undone.")
            if st.button("Delete", type="primary", key=f"delete_{doc['id']}"):
                delete_document(doc["id"], settings)
                st.rerun()


def save_uploads(files, acl: list[str], tags: list[str]) -> list[IngestResult]:
    check_embedding_compatible(settings)
    results = []
    with tempfile.TemporaryDirectory() as tmp:
        for upload in files:
            name = Path(upload.name).name
            path = Path(tmp) / name
            path.write_bytes(upload.getvalue())
            results.append(ingest_file(
                path, source_uri=f"upload://uploads/{name}", display_name=name, acl_groups=acl, tags=tags,
                extra_metadata={"source": "upload:uploads"}, settings=settings))
    return results


def add_documents(files, folder: str, acl: list[str], tags: list[str]) -> None:
    if not files and not folder:
        st.warning("Choose files or enter a folder first.")
        return
    with st.spinner("Reading, chunking and embedding…"):
        results = save_uploads(files or [], acl, tags)
        if folder:
            root = Path(folder).expanduser()
            if root.exists():
                results.extend(ingest_path(root, acl_groups=acl, tags=tags, settings=settings))
            else:
                st.error(f"Folder not found: {root}")
    if results:
        table([{"File": r.source_uri, "Result": r.status, "Chunks": r.chunks, "Note": r.message} for r in results])
        if acl and not set(acl) & set(groups):
            st.info("To see these documents, choose that team under “Answer as” in the sidebar.")
    elif folder and Path(folder).expanduser().exists():
        st.warning("No supported files found in that folder.")


def chunking_page() -> None:
    st.title("Chunking lab")
    st.caption("Try other chunk sizes on a real document. Nothing is saved.")
    doc = pick_document("lab_doc")
    if not doc:
        return
    a, b = st.columns(2)
    target = a.slider("Target tokens", 50, 1500, settings.chunk_target_tokens, 50)
    hard_max = b.slider("Maximum tokens", 100, 2000, settings.chunk_max_tokens, 50)
    if hard_max < target:
        st.warning("The maximum should be at least as large as the target.")
        return
    full = get_document(doc["id"], groups, settings)
    if not full:
        st.error("This document is no longer available.")
        return

    embedder = get_embedder(settings)
    if embedder.max_input_tokens:
        st.caption(f"Chunks always stay within the {embedder.max_input_tokens} tokens {settings.embedding_model} "
                   "can read, including their title and heading.")

    def cut(t: int, m: int) -> list[dict]:
        trial_settings = settings.model_copy(update={"chunk_target_tokens": t, "chunk_max_tokens": m})
        return [vars(c) for c in chunk_document(doc["title"], full["markdown"], trial_settings, embedder)]

    now, trial = cut(settings.chunk_target_tokens, settings.chunk_max_tokens), cut(target, hard_max)
    if not trial:
        st.info("This document has headings but no text to chunk.")
        return

    def average(chunks: list[dict]) -> int:
        return round(sum(c["token_count"] for c in chunks) / max(1, len(chunks)))

    def flagged(chunks: list[dict]) -> int:
        return sum(bool(issues_of(c)) for c in chunks)

    x, y, z = st.columns(3)
    x.metric("Chunks", len(trial), len(trial) - len(now), delta_color="off")
    y.metric("Average tokens", average(trial), average(trial) - average(now), delta_color="off")
    z.metric("Flagged chunks", flagged(trial), flagged(trial) - flagged(now), delta_color="inverse")
    st.caption("The small numbers compare with your current settings.")
    size_chart(trial, "lab_sizes", target, hard_max)
    chunk_cards(trial, doc["title"])


def search_page() -> None:
    st.title("Search")
    st.caption("See what each search method found and how the final order was made.")
    query = st.text_input("Question", EXAMPLES[1])
    k = st.slider("Results", 3, 20, settings.search_top_k)
    if not query.strip():
        return
    report = keyword_report(query, groups, settings)
    hits = hybrid_search(query, groups, top_k=k, settings=settings)

    st.subheader("Keyword search")
    if not report.words:
        st.warning("This question has only common words, so keyword search has nothing to look for.")
    elif report.matches:
        st.success(f"{report.matches} chunks match, and {report.all_words} of them contain every important word.")
    else:
        st.warning("Keyword search found nothing, so the results below come from vector search alone.")
    if report.words:
        words = report.words[::-1]
        show_chart(go.Figure(go.Bar(
            x=[n for _, n in words], y=[w for w, _ in words], orientation="h", marker_color=BLUE, width=0.55,
            text=[n for _, n in words], textposition="outside", cliponaxis=False,
            hovertemplate="“%{y}” is in %{x} chunks<extra></extra>",
        )).update_xaxes(visible=False).update_yaxes(showgrid=False, type="category"),
            "words", 60 + 34 * len(words))
        st.caption("Chunks containing each word, after shortening to its stem. One word is enough to match; "
                   "chunks with more of them rank higher.")

    st.subheader("Combined results")
    if not hits:
        st.info("No results. Check “Answer as” in the sidebar, or add documents.")
        return

    def share(rank: int | None) -> float:
        return 1 / (settings.rrf_k + rank) if rank else 0.0

    names = [f"#{i}" for i in range(1, len(hits) + 1)]
    fig = go.Figure()
    for label, color, ranks in (("Keyword", ORANGE, [h.keyword_rank for h in hits]),
                                ("Vector", BLUE, [h.vector_rank for h in hits])):
        fig.add_bar(name=label, x=[share(r) for r in ranks], y=names, orientation="h", width=0.6,
                    marker=dict(color=color, line=dict(color="#fff", width=2)),
                    customdata=[[r or "not found", place(h.title, h.heading_path)] for r, h in zip(ranks, hits)],
                    hovertemplate="%{customdata[1]}<br>" + label + " rank: %{customdata[0]}<br>"
                                  "Adds %{x:.4f}<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(title="Points from each method (higher rank gives more)")
    fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
    show_chart(fig, "fusion", 110 + 34 * len(hits))
    if settings.rerank_provider != "none":
        st.caption("A reranker set the final order, so it can differ from the points shown.")
    for name, h in zip(names, hits):
        with st.expander(f"{name}  {place(h.title, h.heading_path)}", expanded=name == "#1"):
            st.caption(f"Keyword rank: {h.keyword_rank or 'not found'} · Vector rank: "
                       f"{h.vector_rank or 'not found'} · Score: {h.score:.4f} · {h.source_uri}")
            st.code(h.content, language=None, wrap_lines=True)


def ask_page() -> None:
    st.title("Ask about the company")
    st.caption("Answers come only from your files, and show which file they came from.")
    ready = llm_ready(settings)
    if not ready:
        st.warning("No AI model is connected yet. Add its key to the `.env` file and restart.")
    # Answers belong to the person they were made for; never carry them over to another view.
    if st.session_state.get("chat_groups") != groups:
        st.session_state.chat, st.session_state.chat_groups = [], groups
    chat = st.session_state.chat
    for turn in chat:
        render_turn(turn)

    question = None
    if not chat:
        st.write("Try one of these, or type your own question below.")
        for i, example in enumerate(ASK_EXAMPLES):
            if st.button(example, key=f"example_{i}", disabled=not ready):
                question = example
    question = st.chat_input("Type your question", disabled=not ready) or question
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Reading your files. This can take up to half a minute…"):
            history = [m for t in chat for m in ({"role": "user", "content": t["question"]},
                                                 {"role": "assistant", "content": t["answer"].text}) if t["answer"].text]
            answer = ask_or_explain(question, groups, history)
            if answer is None:
                return
        chat.append({"question": question, "answer": answer})
        st.rerun()
    if chat and st.button("Start over", icon=":material/refresh:"):
        chat.clear()
        st.rerun()


def render_turn(turn: dict) -> None:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        show_answer(turn["answer"])


def show_answer(answer) -> None:
    # Number the files the way a reader sees them: one number per file, in order of appearance.
    files = list(dict.fromkeys(s.source_uri for s in answer.sources))
    number = {s.label: files.index(s.source_uri) + 1 for s in answer.sources}
    text = re.sub(r"\[(S\d+)\]", lambda m: f"[{number[m[1]]}]" if m[1] in number else "", answer.text)
    text = re.sub(r"(\[\d+\])(?:\s*\1)+", r"\1", text)
    st.markdown(text or "I couldn't write an answer. Please try asking in another way.")
    if files:
        st.caption("From: " + "  ·  ".join(f"[{i}] {file_name(uri)}" for i, uri in enumerate(files, 1)))
        with st.expander("Show the text it used"):
            for s in answer.sources:
                st.markdown(f"**[{number[s.label]}] {file_name(s.source_uri)}**")
                st.text(s.snippet)
    if st.session_state.get("advanced"):
        with st.expander("Technical details"):
            for i, call in enumerate(answer.tool_calls, 1):
                st.markdown(f"{i}. `{call['name']}`")
                st.json(call["input"])
            st.caption(f"{answer.steps} model calls · {answer.usage.get('input_tokens', 0):,} tokens in · "
                       f"{answer.usage.get('output_tokens', 0):,} tokens out")


def ask_or_explain(question: str, as_groups: list[str], history: list[dict] | None = None):
    """The answer, or None after showing what went wrong."""
    try:
        return ask(question, as_groups, history=history, settings=settings)
    except LLMError as exc:
        st.error(f"I couldn't answer that. {exc}")
    except httpx.HTTPError:  # its text can hold the service address, so don't show it
        st.error("I couldn't answer that. The search model can't be reached. Please try again.")
    return None


def try_page() -> None:
    st.title("Try it")
    st.caption("Test the assistant on the made-up company, Norvane Logistics. You don't need to know anything about it: "
               "the correct answer is shown next to the assistant's.")
    rows = [json.loads(line) for line in TRY_QUESTIONS.read_text().splitlines() if line.strip()]
    loaded = {file_name(d["source_uri"]) for d in list_documents(audiences, limit=500, settings=settings)}
    if not any(e["doc"] in loaded for r in rows for e in r["evidence"]):
        st.info("The made-up company's files aren't loaded yet. See “Harder tests” in the README.")
        return
    kinds = [k for k in TRY_KINDS if any(r["kind"] == k for r in rows)]
    kind = st.selectbox("What do you want to test?", kinds, format_func=TRY_KINDS.get)
    row = st.radio("Pick a question", [r for r in rows if r["kind"] == kind], format_func=lambda r: r["question"])
    team = [g for g in row["groups"] if g != settings.default_acl_group]
    st.caption(f"Asked as: {audience_label(team[0]).replace(' only', '') if team else 'Any employee'}")
    if st.button("Ask it", type="primary", disabled=not llm_ready(settings)):
        with st.spinner("Reading the files. This can take up to half a minute…"):
            answer = ask_or_explain(row["question"], row["groups"])
        st.session_state.tried = answer and (row["question"], row["groups"], answer)
    tried = st.session_state.get("tried")
    if not tried or tried[:2] != (row["question"], row["groups"]):
        return
    with st.container(border=True):
        st.markdown("**The assistant's answer**")
        show_answer(tried[2])
    with st.container(border=True):
        st.markdown("**The correct answer**")
        if row["answer"]:
            st.markdown(row["answer"])
        elif kind == "restricted":
            st.markdown("It should say it can't find this. The answer is in a private file this person may not see.")
        else:
            st.markdown("It should say it can't find this. No file has the answer.")


def files_page() -> None:
    st.title("Files")
    docs = list_documents(groups, limit=500, settings=settings)
    st.caption(f"The assistant can use these {len(docs)} files to answer you." if docs else "No files yet. Add some to begin.")
    with st.form("add_files", clear_on_submit=True):
        uploads = st.file_uploader("Add files", accept_multiple_files=True,
                                   help="Word, PDF, Excel, PowerPoint, CSV and text files")
        audience = st.selectbox("Who can see them?", audiences, format_func=audience_label)
        if st.form_submit_button("Add files", type="primary"):
            if not uploads:
                st.warning("Choose at least one file first.")
            else:
                try:
                    with st.spinner("Reading the files…"):
                        results = save_uploads(uploads, [audience], [])
                except httpx.HTTPError:
                    st.error("The files couldn't be added because the search model can't be reached. Please try again.")
                    st.stop()
                st.session_state.added = [(file_name(r.source_uri), r.status, r.message) for r in results]
                st.rerun()
    for name, status, message in st.session_state.pop("added", []):
        if status == "error" or status == "skipped":
            reason = "it has no readable text. It may be a scan or a picture." if "no text" in message else "this file couldn't be read."
            st.error(f"{name} was not added: {reason}")
        else:
            st.success(f"{name} is already up to date." if status == "unchanged" else f"{name} was added.")
    if not docs:
        return
    docs.sort(key=lambda d: file_name(d["source_uri"]).lower())
    table([{"File": file_name(d["source_uri"]), "Type": file_type(d["source_uri"]), "Added": d["updated_at"][:10]} for d in docs])

    st.subheader("Look inside a file")
    doc = st.selectbox("File", docs, index=None, placeholder="Choose a file", key="inside",
                       format_func=lambda d: file_name(d["source_uri"]))
    if not doc:
        return
    full = get_document(doc["id"], groups, settings)
    if not full:
        st.error("This file is no longer available.")
        return
    with st.container(border=True, height=420):
        st.text(full["markdown"][:50_000])
    with st.popover("Remove this file", icon=":material/delete:"):
        st.write(f"Remove **{file_name(doc['source_uri'])}**? The assistant will no longer use it.")
        if st.button("Remove", type="primary", key=f"remove_{doc['id']}"):
            delete_document(doc["id"], settings)
            st.rerun()


def map_page() -> None:
    st.title("Embedding map")
    st.caption("Each dot is a chunk. Dots close together have similar meaning to the embedding model.")
    query = st.text_input("Place a question on the map", EXAMPLES[0])
    vector = get_embedder(settings).embed_query(query) if query.strip() else None
    data = embedding_map(groups, vector, settings=settings)
    points = data["points"]
    if not points:
        st.info("The map needs at least three chunks.")
        return
    titles = {p["document_id"]: p["title"] for p in points}
    chosen = st.selectbox("Highlight a document", list(titles), format_func=titles.get)
    fig = go.Figure()
    for name, color, group in (
            ("Other documents", GRAY, [p for p in points if p["document_id"] != chosen]),
            (titles[chosen], BLUE, [p for p in points if p["document_id"] == chosen])):
        fig.add_scatter(
            name=name, x=[p["x"] for p in group], y=[p["y"] for p in group], mode="markers",
            marker=dict(size=13, color=color, line=dict(color="#fff", width=2)),
            customdata=[[html.escape(place(p["title"], p["heading_path"])), p["ord"] + 1] for p in group],
            hovertemplate="%{customdata[0]}<br>Chunk %{customdata[1]}<extra></extra>")
    if data["query"]:
        fig.add_scatter(name="Your question", x=[data["query"][0]], y=[data["query"][1]], mode="markers",
                        marker=dict(size=17, symbol="diamond", color=ORANGE, line=dict(color="#fff", width=2)),
                        hovertemplate="Your question<extra></extra>")
    fig.update_xaxes(showticklabels=False)
    fig.update_yaxes(showticklabels=False)
    show_chart(fig, "map", 480)
    st.caption(f"Flattened from {settings.embedding_dim} dimensions to 2, which keeps {data['explained']:.0%} of the "
               "variation. Use the similarity table for exact closeness.")
    if vector is not None:
        st.subheader("Closest chunks")
        nearest = sorted(points, key=lambda p: -p["similarity"])[:10]
        table([{"Similarity": round(p["similarity"], 3), "Chunk": place(p["title"], p["heading_path"]),
                "Text": p["preview"]} for p in nearest])


def quality_page() -> None:
    st.title("Search quality")
    st.caption("Runs test questions and checks whether the search results contain the full answer.")
    files = sorted((ROOT / "eval").glob("*.jsonl"), key=lambda p: (p.name == "questions.jsonl", p.name))
    path = st.selectbox("Question set", files, format_func=lambda p: p.stem)
    k = st.slider("Results to read per question", 1, 20, settings.search_top_k)
    if st.button("Run the test questions", type="primary"):
        with st.spinner("Searching…"):
            result = evaluate(path, k=k, settings=settings)
            matches = [keyword_report(d["question"], d["groups"], settings).matches for d in result["details"]]
        st.session_state.eval = (path.stem, k, result, matches)
    if "eval" not in st.session_state:
        return
    name, k, result, matches = st.session_state.eval
    found = result["scored"] - len(result["misses"])
    st.subheader(f"Results for {name}")
    a, b, c, d = st.columns(4)
    a.metric(f"Full answer in top {k}", f"{found} of {result['scored']}")
    b.metric("Average rank score (MRR)", f"{result['mrr']:.2f}", help="1.00 means the answer is always complete at the first result.")
    c.metric("Restricted files revealed", result["leaks"], help="This must always be 0.")
    d.metric("Not scored here", result["questions"] - result["scored"],
             help="Questions no file answers. Only the assistant's reply can pass or fail them.")
    if result["questions"] < 50:
        st.info(f"Only {result['questions']} questions in this set. Use at least 50 before trusting the scores.")

    kinds = [(kind, row) for kind, row in result["kinds"].items() if row["scored"]]
    if len(kinds) > 1:
        st.subheader("By kind of question")
        kinds.sort(key=lambda item: item[1]["found"] / item[1]["scored"])
        label = [kind.replace("_", " ") for kind, _ in kinds]
        fig = go.Figure()
        for series, color, values in (("Found", BLUE, [r["found"] for _, r in kinds]),
                                      ("Missed", GRAY, [r["scored"] - r["found"] for _, r in kinds])):
            fig.add_bar(name=series, x=values, y=label, orientation="h", width=0.6,
                        marker=dict(color=color, line=dict(color="#fff", width=2)),
                        hovertemplate="%{y}<br>" + series + ": %{x}<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_xaxes(title="Questions", dtick=1)
        fig.update_yaxes(autorange="reversed", showgrid=False, type="category")
        show_chart(fig, "kinds", 110 + 28 * len(kinds))
        st.caption("Weakest first. For totals and counts, “found” means the needed rows came back, not that they were added up.")

    def outcome(row: dict) -> str:
        if row["leaked"]:
            return "Revealed a restricted file"
        if not row["scored"]:
            return "Not scored here"
        return f"Found, reading {row['rank']}" if row["rank"] else "Missed"

    st.subheader("Every question")
    table([{"Question": d["question"], "Kind": d["kind"].replace("_", " "), "Outcome": outcome(d), "Keyword matches": n,
            "Top result": (d["top"] or ["None"])[0] if set(d["groups"]) <= set(groups) else "Hidden from this view"}
           for d, n in zip(result["details"], matches)])


# ---------- shell ----------

pages = [st.Page(ask_page, title="Ask", icon=":material/chat:", default=True),
         st.Page(try_page, title="Try it", icon=":material/rule:"),
         st.Page(files_page, title="Files", icon=":material/description:")]
if st.session_state.get("advanced"):
    pages = {"": pages, "Technical": [
        st.Page(overview_page, title="Overview", icon=":material/dashboard:"),
        st.Page(documents_page, title="Documents", icon=":material/folder_open:"),
        st.Page(chunking_page, title="Chunking lab", icon=":material/content_cut:"),
        st.Page(search_page, title="Search", icon=":material/search:"),
        st.Page(map_page, title="Embedding map", icon=":material/scatter_plot:"),
        st.Page(quality_page, title="Search quality", icon=":material/checklist:"),
    ]}
page = st.navigation(pages)
try:
    everyone = settings.default_acl_group
    audiences = [everyone, *[g for g in known_groups(settings) if g != everyone]]
except Exception as exc:  # database down or not initialised: say how to fix it
    st.error("Can't read the database. Run `docker compose up -d` and `uv run kb init-db`, then reload.")
    st.caption(type(exc).__name__)
    st.stop()
with st.sidebar:
    viewer = st.selectbox(
        "Answer as", audiences, key="viewer",
        format_func=lambda g: "Any employee" if g == everyone else audience_label(g).replace(" only", ""),
        help="Some files are private to a team. Choose a team to include its files.")
    st.toggle("Show technical pages", key="advanced")
groups = sorted({everyone, viewer})
page.run()
