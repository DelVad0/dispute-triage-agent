"""NovaPay Model Context Protocol (MCP) Server (MCP Python SDK v2 — MCPServer).

Exposes NovaPay's Dispute & Fraud Triage capabilities through the standard MCP
protocol using all three official primitives:
  - Tools:     Hybrid RAG policy search, anti-IDOR transaction lookup, fraud
               telemetry, long-term episodic memories, LangGraph triage, and
               Human-in-the-Loop analyst review.
  - Resources: Read-only URI access to demo accounts (`novapay://accounts`) and
               persisted LangGraph dispute checkpoints (`novapay://disputes/{thread_id}`).
  - Prompts:   Reusable analyst investigation playbook (`investigate_dispute`).

Architectural note (Hexagonal / Zero Duplication):
- This module is a thin protocol adapter; it delegates 100% of business logic to
  `app.rag.retriever`, `app.db.repository`, `app.agent.tools`, `app.memory.store`,
  and `app.agent.graph`.
- In `stdio` transport, `stdout` is strictly reserved for JSON-RPC messages, so all
  logging is routed to `sys.stderr`.

Usage:
    uv run python -m app.mcp.server                        # stdio (Claude Desktop / Cursor / T3 Code)
    uv run python -m app.mcp.server --transport streamable-http
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any, Literal

from mcp.server.mcpserver import MCPServer
from psycopg_pool import ConnectionPool

from app.agent.graph import (
    build_triage_graph,
    create_postgres_checkpointer,
    resume_triage,
    run_triage,
)
from app.agent.tools import get_fraud_telemetry as _get_fraud_telemetry
from app.core.ai_client import AIClient
from app.core.config import get_settings
from app.db.repository import find_transaction_context, list_demo_accounts
from app.memory.store import list_customer_memories
from app.rag.retriever import retrieve_policies

# Critical MCP stdio hygiene: NEVER write logs to stdout (stdout = JSON-RPC frames).
logging.basicConfig(stream=sys.stderr, level=logging.WARNING)
logger = logging.getLogger("novapay.mcp")

mcp = MCPServer(
    name="novapay-dispute-triage",
    title="NovaPay Dispute & Fraud Triage MCP Server",
    description=(
        "Fintech dispute & fraud triage server exposing Hybrid RAG (pgvector + tsvector RRF), "
        "anti-IDOR PostgreSQL transaction lookups, antifraud telemetry, episodic customer memory, "
        "and LangGraph v2 Human-in-the-Loop workflows."
    ),
    instructions=(
        "Usa estas herramientas para investigar disputas bancarias de NovaPay Europe. "
        "Respeta siempre el aislamiento por account_id (anti-IDOR), cita códigos de cláusula "
        "reales (NP-XXX-X.Y) devueltos por search_novapay_policies y nunca apruebes reembolsos "
        "por encima de 250 EUR sin escalar a revisión humana."
    ),
    version="2.0.0",
)


# =============================================================================
# 1. MCP TOOLS (Model-controlled actions & queries)
# =============================================================================


@mcp.tool()
def search_novapay_policies(
    query: str,
    top_k: int = 5,
    category: Literal["fraud", "duplicate", "merchandise", "risk"] | None = None,
) -> list[dict[str, Any]]:
    """Search NovaPay Europe's regulatory policy manuals (PSD2, Visa, Mastercard) via Hybrid RAG RRF.

    Combines pgvector semantic similarity and Spanish tsvector lexical search (RRF k=60)
    over 111 indexed chunks across 4 corporate policy PDFs.
    """
    clamped_k = max(1, min(top_k, 10))
    chunks = retrieve_policies(query=query, top_k=clamped_k, category=category)
    return [
        {
            "clause_id": c.clause_id,
            "section_title": c.section_title,
            "category": c.category,
            "doc_name": c.doc_name,
            "page_number": c.page_number,
            "rrf_score": round(c.rrf_score, 4),
            "semantic_rank": c.semantic_rank,
            "lexical_rank": c.lexical_rank,
            "content": c.content,
        }
        for c in chunks
    ]


@mcp.tool()
def lookup_customer_transaction(
    account_id: str,
    transaction_id: str | None = None,
    merchant_hint: str | None = None,
    amount_hint: float | None = None,
) -> dict[str, Any]:
    """Look up a customer's account risk profile, transaction details, and ±24h duplicate candidates.

    Enforces strict anti-IDOR ownership: `account_id` is mandatory and queries are always
    scoped to that customer's own transactions.
    """
    tx = find_transaction_context(
        account_id=account_id,
        transaction_id=transaction_id,
        merchant_hint=merchant_hint,
        amount_hint=amount_hint,
    )
    if tx is None:
        return {
            "found": False,
            "account_id": account_id.strip().upper(),
            "message": "No matching transaction found for this account and hints.",
        }
    return {"found": True, **tx}


@mcp.tool()
def get_fraud_telemetry(transaction_id: str) -> dict[str, Any]:
    """Fetch antifraud device-fingerprint, IP geolocation, and Visa CE3.0 signals for a transaction."""
    return _get_fraud_telemetry(transaction_id=transaction_id)


@mcp.tool()
def get_customer_memories(account_id: str, limit: int = 5) -> dict[str, Any]:
    """Retrieve persisted long-term episodic dispute memories for a customer account."""
    clamped_limit = max(1, min(limit, 20))
    memories = list_customer_memories(account_id=account_id, limit=clamped_limit)
    return {
        "account_id": account_id.strip().upper(),
        "count": len(memories),
        "memories": memories,
    }


@mcp.tool()
def triage_dispute(
    account_id: str,
    ticket_text: str,
    thread_id: str | None = None,
) -> dict[str, Any]:
    """Execute the full NovaPay LangGraph v2 dispute & fraud triage workflow for a customer message.

    Runs prompt-injection guardrails, parallel DB/RAG/Memory context gathering, deterministic
    compliance risk rules (>250 EUR, risk_score>=75, KYC, pending/refunded), and bounded LLM
    policy resolution with citation post-validation.
    """
    decision = run_triage(
        ticket_text=ticket_text,
        account_id=account_id,
        thread_id=thread_id,
    )
    return decision.model_dump(mode="json")


@mcp.tool()
def review_dispute(
    thread_id: str,
    action: Literal["APPROVE", "REJECT"],
    analyst_notes: str,
) -> dict[str, Any]:
    """Resume a paused Human-in-the-Loop (HITL) dispute checkpoint with an analyst's decision."""
    decision = resume_triage(
        thread_id=thread_id,
        action=action,
        analyst_notes=analyst_notes,
    )
    return decision.model_dump(mode="json")


# =============================================================================
# 2. MCP RESOURCES (Application/client-readable data by URI)
# =============================================================================


@mcp.resource("novapay://accounts", mime_type="application/json")
def read_accounts_resource() -> str:
    """Read-only JSON directory of NovaPay demo accounts, risk profiles, and transactions."""
    return json.dumps({"accounts": list_demo_accounts()}, ensure_ascii=False, indent=2)


@mcp.resource("novapay://disputes/{thread_id}", mime_type="application/json")
def read_dispute_state_resource(thread_id: str) -> str:
    """Read-only JSON snapshot of a persisted LangGraph dispute checkpoint in PostgreSQL."""
    settings = get_settings()
    with ConnectionPool(
        conninfo=settings.database_url,
        max_size=2,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    ) as pool:
        checkpointer = create_postgres_checkpointer(pool)
        graph = build_triage_graph(ai_client=AIClient(settings=settings), checkpointer=checkpointer)
        snapshot = graph.get_state({"configurable": {"thread_id": thread_id}})

    if not snapshot or not snapshot.values or "final_decision" not in snapshot.values:
        return json.dumps(
            {"found": False, "thread_id": thread_id},
            ensure_ascii=False,
            indent=2,
        )

    decision = snapshot.values["final_decision"]
    next_nodes = list(snapshot.next or ())
    return json.dumps(
        {
            "found": True,
            "thread_id": thread_id,
            "next_nodes": next_nodes,
            "is_paused": bool(next_nodes),
            "decision": decision.model_dump(mode="json"),
            "tools_called": snapshot.values.get("tools_called") or [],
            "turn_count": snapshot.values.get("turn_count") or 1,
        },
        ensure_ascii=False,
        indent=2,
    )


# =============================================================================
# 3. MCP PROMPTS (Reusable user-invoked workflows / playbooks)
# =============================================================================


@mcp.prompt()
def investigate_dispute(account_id: str, merchant: str) -> str:
    """Structured analyst playbook to audit a NovaPay card dispute using MCP tools."""
    return (
        f"Actúa como analista senior de disputas y fraude de NovaPay Europe.\n"
        f"Investiga la reclamación de la cuenta `{account_id}` relacionada con el comercio `{merchant}` "
        f"siguiendo estrictamente este orden:\n"
        f"1. Llama a `lookup_customer_transaction(account_id='{account_id}', merchant_hint='{merchant}')` "
        f"para obtener el perfil de riesgo, estado del cargo y posibles duplicados.\n"
        f"2. Llama a `get_customer_memories(account_id='{account_id}')` para revisar si existen "
        f"incidentes previos en su memoria episódica.\n"
        f"3. Si la operación parece fraude o no autorizada, llama a `get_fraud_telemetry(transaction_id=...)`.\n"
        f"4. Llama a `search_novapay_policies(query=...)` para recuperar las cláusulas exactas "
        f"(NP-XXX-X.Y) aplicables al caso.\n"
        f"5. Emite una recomendación clara (`AUTO_APPROVE`, `AUTO_REJECT` o `ESCALATE_HUMAN`) "
        f"citando las cláusulas verificadas y respetando el umbral máximo automático de 250 EUR."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NovaPay Dispute & Fraud Triage MCP Server.")
    parser.add_argument(
        "--transport",
        choices=["stdio", "streamable-http"],
        default="stdio",
        help="MCP transport protocol (default: stdio for local MCP clients).",
    )
    args = parser.parse_args()
    mcp.run(transport=args.transport)


if __name__ == "__main__":
    main()
