"""
Phase 2 - Agent tools.

Each tool returns TWO things (LangChain "content_and_artifact"):
  - content  : short text the LLM reads (with evidence ids it can cite)
  - artifact : list[Evidence] that our code stores in the graph state (never sent to the LLM)

Tools:
  list_papers()                 -> which papers exist (titles + file names)
  search_papers(query, source)  -> hybrid search, optionally inside one paper
  get_page(source, page)        -> full text of one page (when a chunk is cut off)
  web_search(query)             -> only given to the agent when allow_web_search=True
"""
import difflib
import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

from langchain_core.tools import tool

from src import config
from src.state import Evidence
from src.vectorstore import hybrid_search


# ---------------------------------------------------------------- Helpers

@lru_cache(maxsize=1)
def _papers() -> list[dict]:
    if not config.PAPERS_FILE.exists():
        raise FileNotFoundError("papers.json not found. Run: python -m src.ingest --recreate")
    return json.loads(config.PAPERS_FILE.read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def _pages() -> dict[tuple[str, int], dict]:
    pages = {}
    with open(config.PAGES_FILE, encoding="utf-8") as f:
        for line in f:
            p = json.loads(line)
            pages[(p["source"], p["page"])] = p
    return pages


def _short_words(text: str, n: int) -> str:
    words = text.split()
    return " ".join(words[:n]) + (" ..." if len(words) > n else "")


def resolve_source(source: str) -> tuple[str | None, str]:
    """Turn what the LLM wrote into a real file name. Returns (file_name, error_message)."""
    names = [p["source"] for p in _papers()]
    if source in names:
        return source, ""
    # Case-insensitive, or without ".pdf"
    lowered = {n.lower(): n for n in names}
    for candidate in (source.lower(), source.lower() + ".pdf"):
        if candidate in lowered:
            return lowered[candidate], ""
    # Maybe the LLM gave a title instead of a file name
    by_title = {p["title"].lower(): p["source"] for p in _papers()}
    if source.lower() in by_title:
        return by_title[source.lower()], ""
    # Partial match: "react" -> "react_2210.03629.pdf" (only if exactly one paper matches)
    key = source.lower().removesuffix(".pdf")
    partial = [p["source"] for p in _papers()
               if key in p["source"].lower() or key in p["title"].lower()]
    if len(partial) == 1:
        return partial[0], ""
    if len(partial) > 1:
        return None, f"ERROR: '{source}' matches several papers: {', '.join(partial)}. Use the exact file name."
    close = difflib.get_close_matches(source, names, n=3, cutoff=0.4)
    hint = f" Did you mean: {', '.join(close)}?" if close else " Call list_papers to see valid file names."
    return None, f"ERROR: unknown source '{source}'.{hint}"


def chunk_evidence(hit: dict) -> Evidence:
    stem = Path(hit["source"]).stem
    return Evidence(
        id=f"{stem}#p{hit['page']}c{hit['chunk_index']}",
        origin="corpus", source=hit["source"], title=hit.get("title", stem),
        page=hit["page"], text=hit["text"], score=hit.get("score"),
    )


# ---------------------------------------------------------------- Tools

@tool(response_format="content_and_artifact")
def list_papers() -> tuple[str, list[Evidence]]:
    """List every paper in the collection with its file name and title.
    Use it when the question names a paper or method (e.g. 'ReAct') and you want to
    search only inside that paper with search_papers(query, source=<file name>)."""
    lines = [f"- {p['source']} | {p['title']}" for p in _papers()]
    return f"{len(lines)} papers in the collection:\n" + "\n".join(lines), []


@tool(response_format="content_and_artifact")
def search_papers(query: str, source: str | None = None) -> tuple[str, list[Evidence]]:
    """Search the research-paper collection (hybrid keyword + meaning search, reranked).

    Args:
        query: a specific, descriptive search question. Short vague queries work badly:
               prefer "ReAct definition: interleaving reasoning traces and actions"
               over "What is ReAct?".
        source: optional file name from list_papers, to search inside ONE paper only.
    """
    if source:
        resolved, error = resolve_source(source)
        if error:
            return error, []
        source = resolved

    hits = hybrid_search(query, top_k=config.DEFAULT_TOP_K, source=source)
    if not hits:
        return f"No results for '{query}'" + (f" in {source}." if source else "."), []

    evidence = [chunk_evidence(h) for h in hits]
    lines = [
        f"[{e['id']}] {e['title']} | p.{e['page']} | score {e['score']}\n"
        f"{_short_words(e['text'], config.TOOL_TEXT_WORDS)}"
        for e in evidence
    ]
    return "\n\n".join(lines), evidence


@tool(response_format="content_and_artifact")
def get_page(source: str, page: int) -> tuple[str, list[Evidence]]:
    """Read the full cleaned text of one page of a paper.
    Use it when a search result is cut off or you need the surrounding context.

    Args:
        source: file name, as shown in search results or list_papers.
        page: page number (starts at 1).
    """
    resolved, error = resolve_source(source)
    if error:
        return error, []
    record = _pages().get((resolved, page))
    if record is None:
        available = sorted(p for (s, p) in _pages() if s == resolved)
        return f"ERROR: page {page} not found in {resolved}. Available pages: {available}", []

    stem = Path(resolved).stem
    text = _short_words(record["text"], config.MAX_PAGE_WORDS)
    evidence = Evidence(
        id=f"{stem}#p{page}", origin="corpus", source=resolved,
        title=record.get("title", stem), page=page, text=text, score=None,
    )
    return f"[{evidence['id']}] {evidence['title']} | full page {page}\n{text}", [evidence]


@tool(response_format="content_and_artifact")
def web_search(query: str) -> tuple[str, list[Evidence]]:
    """Search the web. Use ONLY if the paper collection does not contain the answer.
    Web results are outside the corpus and must be cited as web sources.

    Args:
        query: a specific search query.
    """
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        return "ERROR: web search is not configured (TAVILY_API_KEY missing).", []
    from tavily import TavilyClient   # imported here so the corpus mode never needs it

    try:
        results = TavilyClient(api_key=api_key).search(query, max_results=config.WEB_MAX_RESULTS)
    except Exception as error:   # network / quota problems must not crash the agent
        return f"ERROR: web search failed ({error}).", []

    evidence = []
    for r in results.get("results", []):
        url = r.get("url", "")
        evidence.append(Evidence(
            id="web#" + hashlib.md5(url.encode()).hexdigest()[:8],
            origin="web", source=url, title=r.get("title", url),
            page=None, text=r.get("content", ""), score=r.get("score"),
        ))
    if not evidence:
        return f"No web results for '{query}'.", []
    lines = [f"[{e['id']}] {e['title']} | {e['source']}\n{_short_words(e['text'], config.TOOL_TEXT_WORDS)}"
             for e in evidence]
    return "\n\n".join(lines), evidence


def get_tools(allow_web_search: bool, disabled=()) -> list:
    """Tools given to a retrieval worker. Web search only when allowed; `disabled` is for ablations."""
    tools = [list_papers, search_papers, get_page]
    if allow_web_search:
        tools.append(web_search)
    return [t for t in tools if t.name not in set(disabled)]
