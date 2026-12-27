"""PDF policy ingestion pipeline for Hybrid RAG (PostgreSQL + pgvector + tsvector).

Pipeline stages:
1. Extract text page-by-page from corporate policy PDFs using PyMuPDF.
2. Strip repeating page headers/footers that add noise to embeddings.
3. Segment by regulatory clause (`NP-XXX-X.Y — Title`), ignoring TOC entries,
   and apply overlap sub-chunking when a clause exceeds `MAX_CHUNK_CHARS`.
4. Generate 768-dim embeddings via Vertex AI (`task_type="RETRIEVAL_DOCUMENT"`).
5. Idempotently replace chunks per document in `policy_chunks`
   (PostgreSQL automatically populates `search_tsv` via the GENERATED column).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import psycopg
import pymupdf
from google import genai
from google.genai import types
from pgvector.psycopg import register_vector

from app.core.config import Settings, get_settings

# Clause heading pattern used across all NovaPay policy manuals, e.g.:
# "NP-FRD-2.1 — Fraude Online sin 3D Secure (...)"
CLAUSE_HEADING_RE = re.compile(r"^(NP-[A-Z]{3}-\d+\.\d+)\s*[—–-]\s*(.+)$")

# Repeating header/footer noise patterns to strip before chunking
NOISE_LINE_PATTERNS = (
    re.compile(r"^NOVAPAY EUROPE E\.M\.I\. S\.A\.\s*\|.*$", re.IGNORECASE),
    re.compile(r"^Confidencial\s*-\s*Uso Interno.*$", re.IGNORECASE),
    re.compile(r"^P[aá]gina\s+\d+(\s+de\s+\d+)?$", re.IGNORECASE),
)

CATEGORY_BY_PREFIX = {
    "NP-FRD": "fraud",
    "NP-DUP": "duplicate",
    "NP-MRC": "merchandise",
    "NP-RSK": "risk",
}

MAX_CHUNK_CHARS = 1500
CHUNK_OVERLAP_CHARS = 200
MIN_CLAUSE_BODY_CHARS = 60  # Filters out Table-of-Contents lines that have no body
EMBED_BATCH_SIZE = 32


@dataclass(frozen=True)
class PolicyChunk:
    """One indexable unit of a policy PDF with full citation metadata."""

    doc_name: str
    clause_id: str
    section_title: str
    category: str
    page_number: int
    content: str


def _is_noise_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    return any(pattern.match(stripped) for pattern in NOISE_LINE_PATTERNS)


def extract_pages(pdf_path: Path) -> list[tuple[int, str]]:
    """Return `(page_number, clean_text)` for every page in `pdf_path`."""
    pages: list[tuple[int, str]] = []
    with pymupdf.open(pdf_path) as doc:
        for page_index, page in enumerate(doc, start=1):
            raw_lines = page.get_text("text").splitlines()
            clean_lines = [line.strip() for line in raw_lines if not _is_noise_line(line)]
            pages.append((page_index, "\n".join(clean_lines)))
    return pages


def _split_long_body(body: str, max_chars: int = MAX_CHUNK_CHARS, overlap: int = CHUNK_OVERLAP_CHARS) -> list[str]:
    """Split a long clause body into overlapping windows respecting line breaks."""
    if len(body) <= max_chars:
        return [body]

    chunks: list[str] = []
    start = 0
    while start < len(body):
        end = min(start + max_chars, len(body))
        if end < len(body):
            # Prefer cutting on a newline or space near the end of the window
            newline_pos = body.rfind("\n", start + max_chars // 2, end)
            space_pos = body.rfind(" ", start + max_chars // 2, end)
            cut = newline_pos if newline_pos != -1 else space_pos
            if cut != -1:
                end = cut
        piece = body[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(body):
            break
        raw_start = max(end - overlap, start + 1)
        # Snap overlap start forward to a clean word/line boundary so words are never cut in half
        next_nl = body.find("\n", raw_start, end)
        next_sp = body.find(" ", raw_start, end)
        if next_nl != -1:
            start = next_nl + 1
        elif next_sp != -1:
            start = next_sp + 1
        else:
            start = raw_start
    return chunks


def _infer_category(clause_id: str) -> str:
    prefix = clause_id[:6]  # e.g. "NP-FRD"
    return CATEGORY_BY_PREFIX.get(prefix, "general")


def chunk_by_clauses(pages: list[tuple[int, str]], doc_name: str) -> list[PolicyChunk]:
    """Segment extracted PDF pages into clause-aware chunks with citation metadata."""
    raw_sections: list[tuple[str, str, int, list[str]]] = []
    current_clause: str | None = None
    current_title: str = ""
    current_page: int = 1
    current_lines: list[str] = []

    def _flush() -> None:
        if current_clause is None:
            return
        body = "\n".join(line for line in current_lines if line).strip()
        # Skip Table of Contents lines (where another clause heading starts immediately)
        if len(body) >= MIN_CLAUSE_BODY_CHARS:
            raw_sections.append((current_clause, current_title, current_page, current_lines.copy()))

    for page_num, page_text in pages:
        for line in page_text.splitlines():
            match = CLAUSE_HEADING_RE.match(line)
            if match:
                _flush()
                current_clause = match.group(1)
                current_title = match.group(2).strip()
                current_page = page_num
                current_lines = []
            elif current_clause is not None:
                current_lines.append(line)

    _flush()

    chunks: list[PolicyChunk] = []
    for clause_id, section_title, page_num, lines in raw_sections:
        body = "\n".join(line for line in lines if line).strip()
        category = _infer_category(clause_id)
        for part in _split_long_body(body):
            # Prefix every sub-chunk with its clause header so embeddings never lose context
            contextualized_content = f"[{clause_id} — {section_title}]\n{part}"
            chunks.append(
                PolicyChunk(
                    doc_name=doc_name,
                    clause_id=clause_id,
                    section_title=section_title,
                    category=category,
                    page_number=page_num,
                    content=contextualized_content,
                )
            )
    return chunks


def embed_texts(texts: list[str], settings: Settings) -> list[list[float]]:
    """Generate 768-dim document embeddings in batches via Vertex AI."""
    client = genai.Client(
        vertexai=True,
        project=settings.gcp_project_id,
        location=settings.gcp_location,
    )
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        # Wrap each text as its own Content object: multimodal embedding models
        # like gemini-embedding-2 treat a plain list[str] as multiple parts of
        # a single input and return only 1 combined embedding.
        batch_contents = [types.Content(parts=[types.Part(text=t)]) for t in batch]
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=batch_contents,
            config=types.EmbedContentConfig(
                task_type="RETRIEVAL_DOCUMENT",
                output_dimensionality=settings.embedding_dimensions,
            ),
        )
        embeddings.extend([emb.values for emb in response.embeddings])
    return embeddings


def ingest_policies(policies_dir: Path = Path("data/policies")) -> int:
    """Parse, chunk, embed, and idempotently load all policy PDFs into PostgreSQL."""
    settings = get_settings()
    pdf_paths = sorted(policies_dir.glob("*.pdf"))
    if not pdf_paths:
        raise FileNotFoundError(f"No PDF files found in {policies_dir.resolve()}")

    total_inserted = 0
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        for pdf_path in pdf_paths:
            pages = extract_pages(pdf_path)
            chunks = chunk_by_clauses(pages, doc_name=pdf_path.name)
            vectors = embed_texts([c.content for c in chunks], settings)

            # Idempotent per document: replace old chunks inside a single transaction
            with conn.cursor() as cur:
                cur.execute("DELETE FROM policy_chunks WHERE doc_name = %s", (pdf_path.name,))
                cur.executemany(
                    """
                    INSERT INTO policy_chunks (
                        doc_name, clause_id, section_title, category, page_number, content, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    [
                        (
                            c.doc_name,
                            c.clause_id,
                            c.section_title,
                            c.category,
                            c.page_number,
                            c.content,
                            vec,
                        )
                        for c, vec in zip(chunks, vectors, strict=True)
                    ],
                )
            conn.commit()
            total_inserted += len(chunks)
            print(f"[OK] {pdf_path.name}: {len(pages)} páginas -> {len(chunks)} chunks indexados")

    print(f"\nTotal indexado en policy_chunks: {total_inserted} chunks.")
    return total_inserted


if __name__ == "__main__":
    ingest_policies()
