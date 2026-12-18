"""Unit tests (normal automated tests, not the AI evaluation). Run: pytest -q"""
from src.ingest import REFERENCES_HEADING, chunk_page, clean_text, is_reference_like
from src.state import add_unique_evidence


def test_references_heading_variants():
    for heading in ["References", "REFERENCES", "7 References", "VII. REFERENCES",
                    "References:", "R EFERENCES", "Bibliography"]:
        assert REFERENCES_HEADING.search(f"some text\n{heading}\n[1] Smith"), heading


def test_references_heading_not_in_sentence():
    assert not REFERENCES_HEADING.search("We list references to prior work below.\n")


def test_clean_text_joins_hyphenated_words():
    assert clean_text("agen-\nts are   great") == "agents are great"


def test_chunks_have_exact_page_and_overlap():
    page = {"source": "a.pdf", "title": "A", "page": 3, "text": " ".join(f"w{i}" for i in range(500))}
    chunks = chunk_page(page)
    assert all(c["page"] == 3 for c in chunks)
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert first[-40:] == second[:40]   # CHUNK_OVERLAP words shared


def test_reference_list_is_detected():
    refs = "\n".join(f"[{i}] Smith et al. Title. arXiv preprint, 2023." for i in range(1, 6))
    assert is_reference_like(refs)


def test_normal_related_work_is_kept():
    text = ("ReAct (Yao et al., 2023) combines reasoning and acting. Reflexion (Shinn et al., 2023) "
            "adds verbal feedback. Toolformer (Schick et al., 2023) learns tool use.")
    assert not is_reference_like(text)


def test_evidence_reducer_removes_duplicates():
    a = {"id": "x#p1c0"}
    b = {"id": "x#p2c0"}
    assert add_unique_evidence([a], [a, b]) == [a, b]
