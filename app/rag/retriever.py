"""Hybrid RAG retriever combining pgvector (semantic) + tsvector (lexical) via RRF.

Why Reciprocal Rank Fusion (RRF) inside a single PostgreSQL query?
- Cosine similarity (`pgvector`) and `ts_rank_cd` (`tsvector`) live on incompatible
  numeric scales, so summing raw scores is brittle.
- RRF fuses *rank positions*: score = 1/(k + rank_semantic) + 1/(k + rank_lexical)
  (standard k=60), promoting chunks that rank well in either or both signals.
- Running both CTEs + FULL OUTER JOIN in one round-trip keeps latency minimal.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
import time

import psycopg
from google import genai
from google.genai import types
from pgvector.psycopg import register_vector

from app.core.ai_client import AIClientUnavailableError, _is_transient_error
from app.core.config import Settings, get_settings
from app.core.pii import redact_pii

RRF_K = 60
CANDIDATE_POOL_SIZE = 20

HYBRID_RRF_SQL = """
WITH query_vec AS (
    SELECT %s::vector AS emb
),
semantic AS (
    SELECT
        id,
        ROW_NUMBER() OVER (ORDER BY embedding <=> (SELECT emb FROM query_vec)) AS rank
    FROM policy_chunks
    WHERE (%s::text IS NULL OR category = %s::text)
    ORDER BY embedding <=> (SELECT emb FROM query_vec)
    LIMIT %s
),
lexical AS (
    SELECT
        id,
        ROW_NUMBER() OVER (
            ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('spanish', %s)) DESC
        ) AS rank
    FROM policy_chunks
    WHERE (%s::text IS NULL OR category = %s::text)
      AND search_tsv @@ websearch_to_tsquery('spanish', %s)
    ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('spanish', %s)) DESC
    LIMIT %s
),
fused AS (
    SELECT
        COALESCE(s.id, l.id) AS id,
        s.rank AS semantic_rank,
        l.rank AS lexical_rank,
        (
            COALESCE(1.0 / (%s + s.rank), 0.0) +
            COALESCE(1.0 / (%s + l.rank), 0.0)
        ) AS rrf_score
    FROM semantic s
    FULL OUTER JOIN lexical l ON s.id = l.id
)
SELECT
    p.id,
    p.doc_name,
    p.clause_id,
    p.section_title,
    p.category,
    p.page_number,
    p.content,
    f.semantic_rank,
    f.lexical_rank,
    f.rrf_score
FROM fused f
JOIN policy_chunks p ON p.id = f.id
ORDER BY f.rrf_score DESC
LIMIT %s;
"""


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved policy chunk with exact citation metadata and RRF diagnostics."""

    id: int
    doc_name: str
    clause_id: str
    section_title: str
    category: str
    page_number: int
    content: str
    semantic_rank: int | None
    lexical_rank: int | None
    rrf_score: float

    @property
    def citation(self) -> str:
        return f"{self.clause_id} ({self.doc_name}, pág. {self.page_number})"


def embed_query(
    query: str,
    settings: Settings,
    max_retries: int = 2,
    retry_base_delay: float = 0.5,
    timeout_seconds: float = 10.0,
    sleep_fn=time.sleep,
) -> list[float]:
    """Embed a PII-redacted search query with transient retries + exponential backoff."""
    clean_query = redact_pii(query).redacted_text
    client = genai.Client(
        vertexai=True,
        project=settings.gcp_project_id,
        location=settings.gcp_location,
    )
    last_exc: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            response = client.models.embed_content(
                model=settings.embedding_model,
                contents=types.Content(parts=[types.Part(text=clean_query)]),
                config=types.EmbedContentConfig(
                    task_type="RETRIEVAL_QUERY",
                    output_dimensionality=settings.embedding_dimensions,
                    http_options=types.HttpOptions(timeout=int(timeout_seconds * 1000)),
                ),
            )
            return response.embeddings[0].values
        except Exception as exc:
            last_exc = exc
            if not _is_transient_error(exc):
                raise
            if attempt >= max_retries:
                break
            sleep_fn(retry_base_delay * (2**attempt) + random.uniform(0.0, 0.25))

    raise AIClientUnavailableError(
        f"Vertex AI Embeddings unavailable after {max_retries + 1} attempts: {last_exc}"
    ) from last_exc


def retrieve_policies(
    query: str,
    top_k: int = 5,
    category: str | None = None,
    settings: Settings | None = None,
) -> list[RetrievedChunk]:
    """Retrieve the top-K most relevant policy chunks via Hybrid Search (pgvector + tsvector RRF)."""
    cfg = settings or get_settings()
    query_embedding = embed_query(query, cfg)

    params = (
        query_embedding,
        category,
        category,
        CANDIDATE_POOL_SIZE,
        query,
        category,
        category,
        query,
        query,
        CANDIDATE_POOL_SIZE,
        RRF_K,
        RRF_K,
        top_k,
    )

    with psycopg.connect(cfg.database_url) as conn:
        register_vector(conn)
        with conn.cursor() as cur:
            cur.execute(HYBRID_RRF_SQL, params)
            rows = cur.fetchall()

    return [
        RetrievedChunk(
            id=row[0],
            doc_name=row[1],
            clause_id=row[2],
            section_title=row[3],
            category=row[4],
            page_number=row[5],
            content=row[6],
            semantic_rank=row[7],
            lexical_rank=row[8],
            rrf_score=float(row[9]),
        )
        for row in rows
    ]


if __name__ == "__main__":
    # Quick CLI smoke test comparing semantic, lexical, and exact-code queries
    sample_queries = [
        "me han cobrado dos veces en Zara el mismo día",
        "código VISA 10.4 fraude online sin 3D Secure",
        "compré criptomonedas MCC 6051 y quiero devolverlo",
        "sentencia Tukowiecka reembolso inmediato negligencia grave",
    ]
    for q in sample_queries:
        print(f"\n=== QUERY: {q} ===")
        results = retrieve_policies(q, top_k=3)
        for idx, r in enumerate(results, start=1):
            print(
                f"  {idx}. {r.citation} | rrf={r.rrf_score:.4f} "
                f"(sem={r.semantic_rank}, lex={r.lexical_rank})"
            )
