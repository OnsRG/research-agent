"""
Phase 1 - Ingestion pipeline.

PDF  ->  title + clean text per page  ->  cut the References section  ->  chunks with overlap
     ->  drop reference-like chunks  ->  dense + sparse vectors (with a "Paper: <title>" header)
     ->  local Qdrant (with source / title / page metadata)

Run from the project root:
    python -m src.ingest              # add / update documents
    python -m src.ingest --recreate   # delete the collection and rebuild from scratch
"""
import argparse
import json
import re
import uuid
import shutil
from pathlib import Path

import pymupdf
from fastembed import SparseTextEmbedding, TextEmbedding
from qdrant_client import QdrantClient, models

from src import config

# A line that is only a references heading. Accepts:
#   "References", "REFERENCES", "7 References", "VII. REFERENCES", "References:", "R EFERENCES" (small caps)
REFERENCES_HEADING = re.compile(
    r"(?:"
    # A) normal: heading at line start, alone or followed by a column gap
    r"^\s*(?:\d+\.?|[IVX]+\.)?\s*"
    r"(?:r\s?e\s?f\s?e\s?r\s?e\s?n\s?c\s?e\s?s|bibliography|reference\s+list|works\s+cited)"
    r"(?:[ \t]*:)?(?=[ \t]{2,}\S|[ \t]*$)"
    r"|"
    # B) heading at the end of a line after a column gap (e.g. 'Limitations      References')
    r"(?<=[ \t]{3})(?:References|REFERENCES)[ \t]*$"
    r"|"
    # C) heading glued to the next word, only exact 'References' / 'REFERENCES' at line start
    r"^[ \t]*(?:References|REFERENCES)(?=[a-z])"
    r")",
    re.IGNORECASE | re.MULTILINE,
)

# Signs that a chunk is a reference list, not real content
REF_MARKERS = re.compile(
    r"et al\.|arXiv|\bProceedings\b|\bConference on\b|\bAdvances in\b|\bpp\.|\bdoi\b|^\s*\[\d{1,3}\]",
    re.IGNORECASE | re.MULTILINE,
)


# ---------------------------------------------------------------- Helpers

def clean_text(text: str) -> str:
    """Fix common PDF extraction problems."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)   # "agen-\nts" -> "agents"
    text = re.sub(r"[ \t]+", " ", text)             # collapse spaces
    text = re.sub(r"\n{3,}", "\n\n", text)          # collapse many empty lines
    return text.strip()


def count_ref_markers(text: str) -> int:
    return len(REF_MARKERS.findall(text))


def is_reference_like(text: str) -> bool:
    return count_ref_markers(text) >= config.REF_MARKER_THRESHOLD


def chunk_header(title: str, page: int) -> str:
    """Context added in front of each chunk for embedding and reranking (NOT shown in citations)."""
    return f"Paper: {title} | Page {page}\n"


def detect_title(doc: pymupdf.Document, pdf_path: Path) -> str:
    """Find the paper title: override > biggest font on page 1 > PDF metadata > file name."""
    if pdf_path.name in config.TITLE_OVERRIDES:
        return config.TITLE_OVERRIDES[pdf_path.name]

    try:
        page = doc[0]
        spans = []
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                if line["dir"] != (1.0, 0.0):          # skip rotated text (arXiv side stamp)
                    continue
                for span in line["spans"]:
                    text = span["text"].strip()
                    if text and "arxiv" not in text.lower() and span["bbox"][1] < page.rect.height * 0.4:
                        spans.append((round(span["size"], 1), span["bbox"][1], text))
        if spans:
            biggest = max(size for size, _, _ in spans)
            title = " ".join(t for size, _, t in sorted(spans, key=lambda s: s[1]) if size == biggest)
            title = re.sub(r"\s+", " ", title).strip()
            if 5 <= len(title) <= 250:
                return title
    except Exception:
        pass

    meta_title = (doc.metadata or {}).get("title", "").strip()
    if 5 <= len(meta_title) <= 250:
        return meta_title
    return pdf_path.stem.replace("_", " ")


# ---------------------------------------------------------------- 1. Read PDFs

def read_pdf(pdf_path: Path) -> tuple[str, list[dict], bool]:
    """Return (title, pages, references_were_cut). Each page is {source, title, page, text}."""
    pages = []
    cut = False
    with pymupdf.open(pdf_path) as doc:
        title = detect_title(doc, pdf_path)
        for page_number, page in enumerate(doc, start=1):
            raw = page.get_text("text", sort=True)   # sort=True keeps reading order better on 2-column papers

            match = REFERENCES_HEADING.search(raw)
            # Only trust the match after the first 2 pages (avoids false hits in a table of contents)
            if config.CUT_REFERENCES and match and page_number > 2:
                before = clean_text(raw[: match.start()])
                if before:
                    pages.append({"source": pdf_path.name, "title": title, "page": page_number, "text": before})
                cut = True
                break

            text = clean_text(raw)
            if len(text) > 50:   # skip empty or almost-empty pages
                pages.append({"source": pdf_path.name, "title": title, "page": page_number, "text": text})
    return title, pages, cut


# ---------------------------------------------------------------- 2. Chunking

def chunk_page(page: dict) -> list[dict]:
    """Split one page into overlapping word windows. Chunks never cross pages, so page numbers stay exact."""
    words = page["text"].split()
    step = config.CHUNK_WORDS - config.CHUNK_OVERLAP
    chunks = []
    for index, start in enumerate(range(0, max(len(words), 1), step)):
        piece = words[start : start + config.CHUNK_WORDS]
        if len(piece) < 20 and index > 0:   # tiny tail already covered by the overlap
            break
        key = f"{page['source']}:{page['page']}:{index}"
        chunks.append({
            # Same input -> same id, so running ingest twice updates instead of duplicating
            "chunk_id": str(uuid.uuid5(uuid.NAMESPACE_URL, key)),
            "source": page["source"],
            "title": page["title"],
            "page": page["page"],
            "chunk_index": index,
            "text": " ".join(piece),
        })
        if start + config.CHUNK_WORDS >= len(words):
            break
    return chunks


# ---------------------------------------------------------------- 3. Qdrant

def create_collection(client: QdrantClient, recreate: bool) -> None:
    exists = client.collection_exists(config.COLLECTION)
    if exists and recreate:
        client.delete_collection(config.COLLECTION)
        exists = False
    if not exists:
        client.create_collection(
            collection_name=config.COLLECTION,
            vectors_config={
                "dense": models.VectorParams(size=config.DENSE_DIM, distance=models.Distance.COSINE),
            },
            sparse_vectors_config={
                # IDF makes rare words count more than common words (this is what BM25 needs)
                "sparse": models.SparseVectorParams(modifier=models.Modifier.IDF),
            },
        )
        print(f"Created collection '{config.COLLECTION}'")


def index_chunks(client: QdrantClient, chunks: list[dict], batch_size: int = 64) -> None:
    dense_model = TextEmbedding(config.DENSE_MODEL)
    sparse_model = SparseTextEmbedding(config.SPARSE_MODEL)

    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        # Embed WITH the header (so "What is ReAct?" matches chunks FROM the ReAct paper),
        # but store the ORIGINAL text in the payload (clean citations).
        texts = [chunk_header(c["title"], c["page"]) + c["text"] for c in batch]
        dense_vectors = list(dense_model.passage_embed(texts))
        sparse_vectors = list(sparse_model.passage_embed(texts))

        points = [
            models.PointStruct(
                id=chunk["chunk_id"],
                vector={
                    "dense": dense.tolist(),
                    "sparse": models.SparseVector(
                        indices=sparse.indices.tolist(), values=sparse.values.tolist()
                    ),
                },
                payload=chunk,
            )
            for chunk, dense, sparse in zip(batch, dense_vectors, sparse_vectors)
        ]
        client.upsert(collection_name=config.COLLECTION, points=points)
        print(f"   indexed {min(i + batch_size, len(chunks))}/{len(chunks)} chunks")


# ---------------------------------------------------------------- Main

def main() -> None:
    parser = argparse.ArgumentParser(description="Index PDFs from data/ into local Qdrant")
    parser.add_argument("--recreate", action="store_true", help="delete and rebuild the collection")
    args = parser.parse_args()

    pdfs = sorted(config.DATA_DIR.glob("*.pdf"))
    if not pdfs:
        raise SystemExit(f"No PDFs found in {config.DATA_DIR}. Run: python scripts/download_papers.py")

    print(f"Reading {len(pdfs)} PDFs...\n")
    all_pages, papers, not_cut = [], [], []
    for pdf in pdfs:
        title, pages, cut = read_pdf(pdf)
        mark = "cut refs" if cut else "NO CUT  "
        print(f" [{mark}] {pdf.name}: {len(pages)} pages | title: {title}")
        if config.CUT_REFERENCES and not cut:
            not_cut.append(pdf.name)
        papers.append({"source": pdf.name, "title": title, "pages": len(pages)})
        all_pages.extend(pages)

    config.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    # Cleaned full pages -> used by the get_page tool
    with open(config.PAGES_FILE, "w", encoding="utf-8") as f:
        for p in all_pages:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    # Paper list -> used by the list_papers tool
    config.PAPERS_FILE.write_text(json.dumps(papers, indent=2, ensure_ascii=False), encoding="utf-8")

    # Chunk, then drop reference-like chunks (safety net if the References cut failed)
    all_chunks = [c for p in all_pages for c in chunk_page(p)]
    chunks = [c for c in all_chunks if not is_reference_like(c["text"])]
    dropped = [c for c in all_chunks if is_reference_like(c["text"])]
    with open(config.FILTERED_FILE, "w", encoding="utf-8") as f:
        for c in dropped:
            f.write(json.dumps({**c, "ref_markers": count_ref_markers(c["text"])}, ensure_ascii=False) + "\n")

    print(f"\nCreated {len(all_chunks)} chunks from {len(all_pages)} pages")
    print(f"Dropped {len(dropped)} reference-like chunks -> check {config.FILTERED_FILE.name}")
    if not_cut:
        print(f"\nWARNING: no References heading found in {len(not_cut)} paper(s):")
        for name in not_cut:
            print(f"   - {name}")
        print("   Open them and look at how the heading is written. The chunk filter above is the safety net.")

    if args.recreate and config.QDRANT_PATH.exists():
        # Delete the whole folder: delete_collection() alone can leave stale data in local mode
        try:
            shutil.rmtree(config.QDRANT_PATH)
            print(f"\nDeleted old index folder {config.QDRANT_PATH.name}/")
        except PermissionError:
            raise SystemExit("Cannot delete qdrant_db/: another program is using it "
                             "(Streamlit, a notebook, another script). Close it and run again.")
        
    client = QdrantClient(path=str(config.QDRANT_PATH))
    try:
        create_collection(client, recreate=args.recreate)
        print("\nEmbedding and indexing...")
        index_chunks(client, chunks)
        total = client.count(config.COLLECTION).count
        print(f"Done. Collection '{config.COLLECTION}' now has {total} chunks.")
        if not args.recreate:
            print("Tip: use --recreate after changing chunking or filters, so old chunks are removed.")
    finally:
        client.close()


if __name__ == "__main__":
    main()
