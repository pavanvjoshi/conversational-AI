from kb.chunking import chunk_markdown, embedding_text
from kb.parsing import parse_file, split_frontmatter


def test_heading_paths():
    md = "# Guide\n\nIntro.\n\n## Deploy\n\nStep one.\n\n### Canary\n\nWatch it.\n\n## Rollback\n\nUndo."
    chunks = chunk_markdown(md)
    assert [c.heading_path for c in chunks] == [
        "Guide", "Guide > Deploy", "Guide > Deploy > Canary", "Guide > Rollback",
    ]
    assert chunks[2].content == "Watch it."
    assert [c.ord for c in chunks] == [0, 1, 2, 3]


def test_heading_inside_code_fence_is_not_a_heading():
    md = "# Script\n\n```bash\n# not a heading\necho hi\n```\n"
    chunks = chunk_markdown(md)
    assert len(chunks) == 1
    assert "# not a heading" in chunks[0].content


def test_packs_paragraphs_up_to_target_and_splits_huge_blocks():
    para = "word " * 200  # ~250 tokens
    md = "# Big\n\n" + "\n\n".join([para] * 4) + "\n\n" + ("x" * 12000)
    chunks = chunk_markdown(md, target_tokens=400, max_tokens=700)
    assert all(c.token_count <= 700 for c in chunks)
    assert len(chunks) >= 4


def test_frontmatter_and_title(tmp_path):
    meta, body = split_frontmatter("---\nowner: platform\ntags: a, b\n---\n# Title\n\nBody")
    assert meta == {"owner": "platform", "tags": "a, b"}
    assert body.startswith("# Title")
    f = tmp_path / "note.md"
    f.write_text("---\nowner: x\n---\n# Real title\n\ntext")
    parsed = parse_file(f)
    assert parsed.title == "Real title"
    assert parsed.frontmatter["owner"] == "x"


def test_code_file_wrapped_in_fence(tmp_path):
    f = tmp_path / "tool.py"
    f.write_text("def f():\n    return 1\n")
    parsed = parse_file(f)
    assert parsed.markdown.startswith("# tool.py")
    assert "```python" in parsed.markdown


def test_place_does_not_repeat_title():
    from kb.chunking import place

    assert place("Runbook", "Runbook > Deploy") == "Runbook > Deploy"
    assert place("Runbook", "Runbook") == "Runbook"
    assert place("benefits", "") == "benefits"
    assert place("Runbook", "Deploy") == "Runbook > Deploy"


def test_embedding_text_includes_place():
    text = embedding_text("Runbook", "Deploy > Canary", "Watch it.", "About payments canary.")
    assert text.splitlines()[0] == "Runbook > Deploy > Canary"
    assert "About payments canary." in text


def test_split_table_repeats_its_header():
    rows = "\n".join(f"| North{i} | {i} |" for i in range(600))
    chunks = chunk_markdown(f"# Sales\nTotals by region\n| Region | Revenue |\n| --- | --- |\n{rows}\n", 200, 300)
    assert len(chunks) > 5
    assert all("| Region | Revenue |\n| --- | --- |" in c.content for c in chunks)
    assert all(c.token_count <= 300 for c in chunks)
    joined = "\n".join(c.content for c in chunks)
    assert all(joined.count(f"| North{i} |") == 1 for i in range(600))


def test_table_inside_code_is_left_alone():
    rows = "\n".join(f"| a{i} | b |" for i in range(600))
    chunks = chunk_markdown(f"```\n| h | i |\n| --- | --- |\n{rows}\n```", 200, 300)
    assert sum("| h | i |" in c.content for c in chunks) == 1


def test_long_line_is_cut_between_sentences():
    sentence = "The register is reviewed every month. "
    chunks = chunk_markdown(sentence * 200, 100, 100)
    assert "".join(c.content + " " for c in chunks) == sentence * 200


def test_short_sections_join_a_neighbour_and_keep_their_headings():
    md = "# Falcon\n\n## Lead\n\nAsha.\n\n## Budget\n\n90k.\n\n## Status\n\n" + "On track. " * 40 + "\n\n## City\n\nPune."
    assert len(chunk_markdown(md)) == 4
    chunks = chunk_markdown(md, min_tokens=30)
    assert len(chunks) == 1
    assert chunks[0].heading_path == "Falcon"
    assert "## Lead\n\nAsha." in chunks[0].content and "## City\n\nPune." in chunks[0].content
    big = "On track. " * 60
    kept = chunk_markdown(f"# A\n\n## One\n\n{big}\n\n## Two\n\n{big}", min_tokens=30)
    assert [c.heading_path for c in kept] == ["A > One", "A > Two"]


def test_chunks_fit_the_embedding_model():
    from kb.config import Settings
    from kb.ingest import chunk_document

    class TwoCharTokens:  # a tokenizer much stricter than the estimate
        max_input_tokens = 200

        def count_tokens(self, text):
            return (len(text) + 1) // 2

    embedder, title = TwoCharTokens(), "A fairly long document title"
    rows = "\n".join(f"| CUST-{i} | {i} |" for i in range(300))
    md = "# Notes\n\n" + "Plain words here. " * 200 + f"\n\n## Accounts\n\n| Id | N |\n| --- | --- |\n{rows}\n\n## End\n\nBye."
    chunks = chunk_document(title, md, Settings(_env_file=None), embedder)
    assert len(chunks) > 10
    for c in chunks:
        assert embedder.count_tokens(embedding_text(title, c.heading_path, c.content, None)) <= 200
