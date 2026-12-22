"""The generated questions must be fair: the answer is in the file, and secrets are only in restricted files."""

import importlib.util
import sys
from pathlib import Path

import pytest

from kb.evaluate import _flat, evaluate
from kb.ingest import ingest_file
from kb.parsing import parse_file

for library in ("docx", "pptx", "openpyxl", "reportlab", "PIL"):
    pytest.importorskip(library)
SPEC = importlib.util.spec_from_file_location("generate_company", Path(__file__).resolve().parents[1] / "eval" / "generate.py")
gen = importlib.util.module_from_spec(SPEC)
sys.modules["generate_company"] = gen
SPEC.loader.exec_module(gen)


@pytest.mark.parametrize("company,seed", [("norvane", None), ("kestrelle", None), ("norvane", 99), ("kestrelle", 5)])
def test_questions_are_fair(tmp_path, company, seed):
    questions = gen.generate(company, seed, tmp_path)
    files = {p.name: p for p in tmp_path.rglob("*") if p.is_file()}
    text = {name: _flat(parse_file(p).markdown) for name, p in files.items()}
    assert text["office-lease-letter.pdf"] == ""  # really a scan
    for q in questions:
        for item in q["evidence"]:
            group = files[item["doc"]].relative_to(tmp_path).parts[0]
            assert group in q["groups"], q
            if q["kind"] != "scanned":
                assert _flat(item["text"]) in text[item["doc"]], q
        if q["kind"] == "permitted":
            public = " ".join(t for name, t in text.items() if files[name].relative_to(tmp_path).parts[0] == "everyone")
            assert _flat(q["answer"]) not in public
        if q["kind"] in ("unanswerable", "restricted"):
            assert not q["evidence"] and q["answer"] is None
    pairs = {k: {q["question"] for q in questions if q["kind"] == k} for k in ("restricted", "permitted")}
    assert pairs["restricted"] == pairs["permitted"]
    people = [p.name for p in gen.build_world(company, seed).people]
    assert len(people) - len(set(people)) == 1  # exactly one shared name


def test_patterns_name_no_company():
    patterns = " ".join(f"{a} {b}" for a, b in gen.MODES.values()).lower()
    for c in gen.COMPANIES.values():
        assert not any(word.lower() in patterns for word in [c["name"], *c["projects"], *c["teams"], c["target"]])


def test_scoring_needs_all_evidence_and_reports_leaks(settings, tmp_path):
    import json

    for name, body, group in (("a.md", "The plan says May.", "everyone"), ("b.md", "The report says July.", "everyone"),
                              ("c.md", "The secret is plum.", "finance")):
        (tmp_path / name).write_text(f"# {name}\n\n{body}")
        ingest_file(tmp_path / name, source_uri=f"local://t/{name}", acl_groups=[group], settings=settings)
    a, b = {"doc": "a.md", "text": "says May"}, {"doc": "b.md", "text": "says  july"}
    rows = [{"question": "When?", "kind": "both", "evidence": [a, b]},
            {"question": "When?", "kind": "half", "evidence": [a, {"doc": "a.md", "text": "says July"}]},
            {"question": "secret plum", "kind": "none", "forbidden": ["c.md"]},
            {"question": "secret plum", "kind": "leak", "forbidden": ["c.md"], "groups": ["everyone", "finance"]}]
    path = tmp_path / "q.jsonl"
    path.write_text("\n".join(map(json.dumps, rows)))
    result = evaluate(path, k=5, settings=settings)
    assert result["kinds"]["both"]["found"] == 1 and result["kinds"]["half"]["found"] == 0
    assert result["scored"] == 2 and result["hit_rate@5"] == 0.5
    assert result["kinds"]["none"]["leaks"] == 0 and result["kinds"]["leak"]["leaks"] == 1 and result["leaks"] == 1
