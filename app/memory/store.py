"""Long-term cross-thread episodic memory store backed by PostgreSQL + pgvector.

Each closed dispute (automatic or after HITL analyst sign-off) is summarized,
embedded (768-dim via Vertex AI), and persisted in `customer_memories` strictly
scoped by `account_id` (multi-tenant / anti-IDOR isolation).

When the same customer opens a future dispute in a brand-new `thread_id`,
`retrieve_customer_memories()` fetches the top-K most semantically relevant
past episodes for that account so both the LLM and human analysts have full
historical context.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
import os
from typing import Any

import psycopg
from google import genai
from google.genai import types
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from app.agent.schemas import TriageDecision
from app.core.config import Settings, get_settings
from app.core.pii import redact_pii


@dataclass(frozen=True)
class CustomerMemory:
    """One retrieved long-term episodic memory for an account."""

    id: int
    account_id: str
    thread_id: str
    transaction_id: str | None
    decision: str
    decided_by: str
    summary: str
    analyst_notes: str | None
    created_at: str
    similarity: float | None = None


def _embed_memory_text(text: str, task_type: str, settings: Settings) -> list[float]:
    clean_text = redact_pii(text).redacted_text
    client = genai.Client(
        vertexai=True,
        project=settings.gcp_project_id,
        location=settings.gcp_location,
    )
    response = client.models.embed_content(
        model=settings.embedding_model,
        contents=types.Content(parts=[types.Part(text=clean_text)]),
        config=types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=settings.embedding_dimensions,
        ),
    )
    return response.embeddings[0].values


def build_memory_summary(
    decision: TriageDecision,
    db_context: dict[str, Any] | None = None,
) -> str:
    """Create a concise, auditable episodic summary suitable for embedding and display."""
    today = datetime.now(UTC).strftime("%Y-%m-%d")
    tx_part = decision.transaction_id or "TXN desconocida"
    if db_context:
        merchant = db_context.get("merchant_name", "comercio desconocido")
        amount = db_context.get("amount_eur")
        amount_str = f"{amount:.2f} EUR" if isinstance(amount, (int, float)) else ""
        tx_part = f"{tx_part} ({merchant}, {amount_str})"

    cites = ", ".join(decision.citations) if decision.citations else "sin citas"
    flags = f" | Alertas: {', '.join(decision.risk_flags)}" if decision.risk_flags else ""
    notes = f" | Notas analista: {decision.analyst_notes}" if decision.analyst_notes else ""
    return (
        f"[{today}] {tx_part} -> {decision.decision} (vía {decision.decided_by}). "
        f"Cláusulas: {cites}{flags}{notes}."
    )


def save_customer_memory(
    account_id: str | None,
    thread_id: str,
    decision: TriageDecision,
    db_context: dict[str, Any] | None = None,
    settings: Settings | None = None,
) -> bool:
    """Persist a closed dispute episode into `customer_memories` (best-effort)."""
    if (
        not account_id
        or os.getenv("NOVAPAY_EVAL_MODE") == "1"
        or os.getenv("NOVAPAY_DISABLE_MEMORY_WRITE") == "1"
    ):
        return False

    summary = build_memory_summary(decision, db_context)

    try:
        cfg = settings or get_settings()
        vector = _embed_memory_text(summary, "RETRIEVAL_DOCUMENT", cfg)
        with psycopg.connect(cfg.database_url) as conn:
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO customer_memories (
                        account_id, thread_id, transaction_id, decision,
                        decided_by, summary, analyst_notes, embedding
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        account_id.strip().upper(),
                        thread_id,
                        decision.transaction_id,
                        decision.decision,
                        decision.decided_by,
                        summary,
                        decision.analyst_notes,
                        vector,
                    ),
                )
            conn.commit()
        return True
    except Exception:
        # Memory persistence should never break a completed customer triage response
        return False


def retrieve_customer_memories(
    account_id: str | None,
    query: str,
    top_k: int = 3,
    settings: Settings | None = None,
) -> list[CustomerMemory]:
    """Semantic search over past episodes strictly scoped to `account_id`."""
    if not account_id or os.getenv("NOVAPAY_EVAL_MODE") == "1":
        return []

    norm_account = account_id.strip().upper()
    try:
        cfg = settings or get_settings()
        with psycopg.connect(cfg.database_url, row_factory=dict_row) as conn:
            # Fast 1ms short-circuit: skip Vertex AI embedding call if account has 0 memories
            with conn.cursor() as cur:
                cur.execute(
                    "SELECT EXISTS(SELECT 1 FROM customer_memories WHERE account_id = %s) AS has_mem;",
                    (norm_account,),
                )
                row = cur.fetchone()
                if not row or not row["has_mem"]:
                    return []

            query_vec = _embed_memory_text(query, "RETRIEVAL_QUERY", cfg)
            register_vector(conn)
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        id, account_id, thread_id, transaction_id, decision,
                        decided_by, summary, analyst_notes, created_at,
                        1.0 - (embedding <=> %s::vector) AS similarity
                    FROM customer_memories
                    WHERE account_id = %s
                      AND embedding IS NOT NULL
                    ORDER BY embedding <=> %s::vector ASC, created_at DESC
                    LIMIT %s;
                    """,
                    (query_vec, norm_account, query_vec, top_k),
                )
                rows = cur.fetchall()
    except Exception:
        return []

    return [
        CustomerMemory(
            id=int(r["id"]),
            account_id=r["account_id"],
            thread_id=r["thread_id"],
            transaction_id=r["transaction_id"],
            decision=r["decision"],
            decided_by=r["decided_by"],
            summary=r["summary"],
            analyst_notes=r["analyst_notes"],
            created_at=r["created_at"].isoformat(),
            similarity=round(float(r["similarity"]), 4) if r["similarity"] is not None else None,
        )
        for r in rows
    ]


def list_customer_memories(
    account_id: str,
    limit: int = 10,
    settings: Settings | None = None,
) -> list[dict[str, Any]]:
    """Return the most recent long-term memories for an account (for API/UI inspection)."""
    cfg = settings or get_settings()
    with psycopg.connect(cfg.database_url, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT id, account_id, thread_id, transaction_id, decision,
                       decided_by, summary, analyst_notes, created_at
                FROM customer_memories
                WHERE account_id = %s
                ORDER BY created_at DESC
                LIMIT %s;
                """,
                (account_id.strip().upper(), limit),
            )
            rows = cur.fetchall()

    return [
        {
            "id": int(r["id"]),
            "account_id": r["account_id"],
            "thread_id": r["thread_id"],
            "transaction_id": r["transaction_id"],
            "decision": r["decision"],
            "decided_by": r["decided_by"],
            "summary": r["summary"],
            "analyst_notes": r["analyst_notes"],
            "created_at": r["created_at"].isoformat(),
        }
        for r in rows
    ]
