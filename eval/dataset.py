"""
Loading the evaluation dataset and finding the GOLD pages.

A gold source is {"paper": "2210.03629", "terms": ["ALFWorld", "WebShop"]}:
  - paper : text found in the PDF file name (the arXiv id is the most stable choice)
  - terms : words that must ALL appear on a page for it to count as a gold page

Gold pages are computed from YOUR data/processed/pages.jsonl with plain text matching, NOT with the
retriever. That keeps the retrieval metric honest (the retriever is never graded against itself) and
means no page number has to be typed by hand.
"""
import json
import re
import unicodedata
from functools import lru_cache

from src import config


def normalize(text: str) -> str:
    """Lower-case, fix ligatures and odd dashes, collapse whitespace (PDF text wraps lines anywhere)."""
    text = unicodedata.normalize("NFKC", text).lower()
    text = re.sub(r"[‐-―−]", "-", text)
    return re.sub(r"\s+", " ", text)


@lru_cache(maxsize=1)
def load_pages() -> list[dict]:
    pages = []
    with open(config.PAGES_FILE, encoding="utf-8") as f:
        for line in f:
            page = json.loads(line)
            page["norm"] = normalize(page["text"])
            pages.append(page)
    return pages


def load_dataset(path=None) -> list[dict]:
    return json.loads((path or config.DATASET_FILE).read_text(encoding="utf-8"))


def papers_matching(paper_key: str, pages: list[dict] | None = None) -> list[str]:
    key = paper_key.lower()
    sources = {p["source"] for p in (pages if pages is not None else load_pages())}
    return sorted(s for s in sources if key in s.lower())


def pages_with_terms(terms: list[str], paper_key: str | None = None,
                     pages: list[dict] | None = None) -> list[tuple[str, int]]:
    """(source, page) of every page whose text contains ALL terms (optionally only inside one paper)."""
    pages = pages if pages is not None else load_pages()
    wanted = [normalize(t) for t in terms]
    allowed = set(papers_matching(paper_key, pages)) if paper_key else None
    return [(p["source"], p["page"]) for p in pages
            if (allowed is None or p["source"] in allowed) and all(t in p["norm"] for t in wanted)]


def resolve_gold(item: dict, pages: list[dict] | None = None) -> list[dict]:
    """For each gold source of an item: {"paper", "pages": [(source, page), ...]} (empty list = unresolved)."""
    resolved = []
    for gold in item.get("gold_sources", []):
        found = pages_with_terms(gold.get("terms", []), gold["paper"], pages) if gold.get("terms") else [
            (p["source"], p["page"]) for p in (pages if pages is not None else load_pages())
            if p["source"] in papers_matching(gold["paper"], pages)]
        resolved.append({"paper": gold["paper"], "pages": found})
    return resolved


def hit_rate(item: dict, evidence: list[dict], pages: list[dict] | None = None) -> float | None:
    """Fraction of the item's gold sources for which at least one retrieved evidence item is on a gold page.
    None when the item has no resolvable gold source (e.g. unanswerable questions)."""
    gold = [g for g in resolve_gold(item, pages) if g["pages"]]
    if not gold:
        return None
    retrieved = {(e["source"], e["page"]) for e in evidence if e.get("page") is not None}
    return sum(any(p in retrieved for p in g["pages"]) for g in gold) / len(gold)
