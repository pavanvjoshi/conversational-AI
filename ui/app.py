"""Visual console for the knowledge base. Run with: uv run streamlit run ui/app.py

It runs on this machine only and has no login. "View as" plays the role of the signed-in user.
"""

from __future__ import annotations

import html
import tempfile
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from anthropic import APIError

from kb.agent import ask
from kb.chunking import embedding_text, place
from kb.config import get_settings
from kb.db import check_embedding_compatible
from kb.embeddings import get_embedder
from kb.evaluate import evaluate
from kb.ingest import chunk_document, delete_document, ingest_file, ingest_path
from kb.insights import chunk_issues, embedding_map, keyword_report, known_groups, list_chunks, overview
from kb.search import get_document, hybrid_search, list_documents

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GRAY, INK, MUTED, GRID = "#257de0", "#f47230", "#c4c4c4", "#191919", "#666666", "#e8e8e8"
EXAMPLES = ["How do I roll back the payments service?", "Why did we choose Kafka over RabbitMQ?",
            "What is the daily meal limit when travelling?"]

st.set_page_config(page_title="Knowledge base console", page_icon=":material/hub:", layout="wide")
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
        ("6 · Answer", "Claude", f"{settings.answer_model}, cites its sources"),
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
        "Context notes written by Claude": f"{data['chunks_with_notes']} of {data['chunks']} chunks",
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


def add_documents(files, folder: str, acl: list[str], tags: list[str]) -> None:
    if not files and not folder:
        st.warning("Choose files or enter a folder first.")
        return
    results = []
    with st.spinner("Reading, chunking and embedding…"):
        check_embedding_compatible(settings)
        with tempfile.TemporaryDirectory() as tmp:
            for upload in files or []:
                name = Path(upload.name).name
                path = Path(tmp) / name
                path.write_bytes(upload.getvalue())
                results.append(ingest_file(
                    path, source_uri=f"upload://uploads/{name}", display_name=name, acl_groups=acl, tags=tags,
                    extra_metadata={"source": "upload:uploads"}, settings=settings))
        if folder:
            root = Path(folder).expanduser()
            if root.exists():
                results.extend(ingest_path(root, acl_groups=acl, tags=tags, settings=settings))
            else:
                st.error(f"Folder not found: {root}")
    if results:
        table([{"File": r.source_uri, "Result": r.status, "Chunks": r.chunks, "Note": r.message} for r in results])
        if acl and not set(acl) & set(groups):
            st.info("To see these documents, add one of their groups under “View as” in the sidebar.")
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
        st.info("No results. Check “View as” in the sidebar, or add documents.")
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
    st.title("Ask")
    key = settings.anthropic_api_key
    if not key:
        st.warning("Answers need a Claude API key. Add `ANTHROPIC_API_KEY=…` to the `.env` file in the project "
                   "folder and restart the console. Every other page works without it.")
    # Answers belong to the groups they were made for; never carry them over to another view.
    if st.session_state.get("chat_groups") != groups:
        st.session_state.chat, st.session_state.chat_groups = [], groups
    chat = st.session_state.chat
    if chat and st.button("Clear chat", icon=":material/refresh:"):
        chat.clear()
        st.rerun()
    for turn in chat:
        render_turn(turn)
    question = st.chat_input("Ask about your documents", disabled=not key)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.chat_message("assistant"), st.spinner("Searching and reading…"):
            history = [m for t in chat for m in ({"role": "user", "content": t["question"]},
                                                 {"role": "assistant", "content": t["answer"].text}) if t["answer"].text]
            try:
                answer = ask(question, groups, history=history, settings=settings)
            except APIError as exc:
                st.error(f"Claude could not answer: {exc}")
                return
        chat.append({"question": question, "answer": answer})
        st.rerun()


def render_turn(turn: dict) -> None:
    answer = turn["answer"]
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        st.markdown(answer.text or "_No answer was returned._")
        with st.expander(f"Sources ({len(answer.sources)})"):
            for s in answer.sources:
                st.markdown(f"**{s.label}** · {place(s.title, s.heading_path)}")
                st.caption(s.source_uri)
                st.code(s.snippet, language=None, wrap_lines=True)
        with st.expander("How it got there"):
            st.markdown("1. Searched your question before calling Claude")
            for i, call in enumerate(answer.tool_calls, 2):
                st.markdown(f"{i}. Claude used `{call['name']}`")
                st.json(call["input"])
            st.caption(f"{answer.steps} model calls · {answer.usage.get('input_tokens', 0):,} tokens in · "
                       f"{answer.usage.get('output_tokens', 0):,} tokens out")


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
    st.caption("Runs your test questions and checks whether the right document comes back.")
    path = ROOT / "eval" / "questions.jsonl"
    k = st.slider("Count a hit in the top", 1, 10, 5)
    if st.button("Run the test questions", type="primary"):
        with st.spinner("Searching…"):
            result = evaluate(path, k=k, settings=settings)
            matches = {d["question"]: keyword_report(d["question"], [settings.default_acl_group], settings).matches
                       for d in result["details"]}
        st.session_state.eval = (k, result, matches)
    if "eval" not in st.session_state:
        return
    k, result, matches = st.session_state.eval
    silent = sum(n == 0 for n in matches.values())
    a, b, c = st.columns(3)
    a.metric(f"Found in top {k}", f"{result[f'hit_rate@{k}']:.0%}")
    b.metric("Average rank score (MRR)", f"{result['mrr']:.2f}", help="1.00 means the right document is always first.")
    c.metric("No keyword match", f"{silent} of {result['questions']}", help="These rely on vector search alone.")
    if result["questions"] < 50:
        st.info(f"Only {result['questions']} questions so far. Use at least 50 real ones before trusting these scores.")
    table([{"Question": d["question"], "Rank of right document": str(d["rank"] or "Missed"),
            "Keyword matches": matches[d["question"]], "Top result": (d["top"] or ["None"])[0]}
           for d in result["details"]])
    st.caption("Keyword matches are counted for the default group.")


# ---------- shell ----------

page = st.navigation([
    st.Page(overview_page, title="Overview", icon=":material/dashboard:", default=True),
    st.Page(documents_page, title="Documents", icon=":material/description:"),
    st.Page(chunking_page, title="Chunking lab", icon=":material/content_cut:"),
    st.Page(search_page, title="Search", icon=":material/search:"),
    st.Page(map_page, title="Embedding map", icon=":material/scatter_plot:"),
    st.Page(ask_page, title="Ask", icon=":material/chat:"),
    st.Page(quality_page, title="Search quality", icon=":material/checklist:"),
])
try:
    available = known_groups(settings)
except Exception as exc:  # database down or not initialised: say how to fix it
    st.error("Can't read the database. Run `docker compose up -d` and `uv run kb init-db`, then reload.")
    st.caption(type(exc).__name__)
    st.stop()
with st.sidebar:
    extra = st.multiselect("View as", [g for g in available if g != settings.default_acl_group],
                           accept_new_options=True, placeholder="Add a group",
                           help="Shows only what someone in these groups may read.")
    st.caption(f"Always includes “{settings.default_acl_group}”.")
groups = sorted({settings.default_acl_group, *extra})
page.run()
