"""LangGraph node implementations (LLM extraction/resolution + deterministic risk rules)."""

from __future__ import annotations

import json
from typing import Any

from app.agent.schemas import LLMResolution, TicketExtraction, TriageDecision
from app.agent.state import TriageState
from app.core.ai_client import AIClient
from app.db.repository import find_transaction_context
from app.rag.retriever import retrieve_policies

# Deterministic policy thresholds (NovaPay Risk Guidelines NP-RSK-1.1..1.4)
AUTO_APPROVE_MAX_EUR = 250.00
HIGH_RISK_SCORE_THRESHOLD = 75
REPEAT_DISPUTE_90D_THRESHOLD = 3


def guardrail_and_extract(state: TriageState, ai_client: AIClient) -> dict[str, Any]:
    """Node 1: Detect prompt injection and extract transaction_id + clean RAG query."""
    extraction = ai_client.run_structured(
        prompt_name="extract_v1",
        variables={"ticket_text": state["ticket_text"]},
        response_schema=TicketExtraction,
        trace_metadata={"node": "guardrail_and_extract"},
    )
    if extraction.prompt_injection_detected:
        return {
            "extraction": extraction,
            "risk_flags": ["PROMPT_INJECTION_DETECTED"],
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": ["NP-RSK-2.1"],
            "force_reason": extraction.injection_reason
            or "Posible intento de manipulación o ingeniería social detectado.",
        }
    return {"extraction": extraction}


def _resolve_tx_id(state: TriageState) -> str | None:
    """Return resolved transaction_id from DB lookup or LLM extraction."""
    db = state.get("db_context")
    if db and db.get("transaction_id"):
        return db["transaction_id"]
    extraction = state.get("extraction")
    return extraction.transaction_id if extraction else None


def gather_context(state: TriageState) -> dict[str, Any]:
    """Node 2: Fetch objective facts from PostgreSQL + relevant clauses via Hybrid RAG."""
    extraction = state["extraction"]

    db_context = find_transaction_context(
        transaction_id=extraction.transaction_id,
        account_id=state.get("account_id"),
        merchant_hint=extraction.merchant_hint,
        amount_hint=extraction.amount_hint,
    )

    chunks = retrieve_policies(query=extraction.search_query, top_k=5)
    serialized_chunks = [
        {
            "clause_id": c.clause_id,
            "section_title": c.section_title,
            "doc_name": c.doc_name,
            "page_number": c.page_number,
            "category": c.category,
            "citation": c.citation,
            "rrf_score": round(c.rrf_score, 4),
            "content": c.content,
        }
        for c in chunks
    ]

    return {
        "db_context": db_context,
        "retrieved_chunks": serialized_chunks,
    }


def risk_check(state: TriageState) -> dict[str, Any]:
    """Node 3 (100% DETERMINISTIC Python, 0 LLM): enforce hard NovaPay risk & status rules."""
    db = state.get("db_context")

    # 1. Missing or non-existent transaction -> mandatory escalation (NP-RSK-2.1)
    if db is None:
        return {
            "risk_flags": ["TRANSACTION_NOT_FOUND"],
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": ["NP-RSK-2.1"],
            "force_reason": "No se ha encontrado la transacción indicada en los registros de NovaPay.",
        }

    # 2. Terminal / non-disputable transaction statuses -> deterministic AUTO_REJECT
    status = db["status"]
    if status == "pending":
        return {
            "risk_flags": ["STATUS_PENDING_HOLD"],
            "force_decision": "AUTO_REJECT",
            "force_citations": ["NP-DUP-1.2"],
            "force_reason": "La operación es una preautorización pendiente de liquidación; no procede contracargo.",
        }
    if status == "refunded":
        return {
            "risk_flags": ["ALREADY_REFUNDED"],
            "force_decision": "AUTO_REJECT",
            "force_citations": ["NP-RSK-3.1"],
            "force_reason": "La transacción ya consta como reembolsada (prevención de doble abono).",
        }
    if status in ("disputed", "chargeback_lost"):
        return {
            "risk_flags": ["ALREADY_DISPUTED"],
            "force_decision": "AUTO_REJECT",
            "force_citations": ["NP-RSK-3.2"],
            "force_reason": f"La transacción ya tiene un expediente previo en estado '{status}'.",
        }

    # 3. Hard escalation triggers (accumulate ALL flags so the human analyst gets full context)
    risk_flags: list[str] = []
    citations: list[str] = []
    reasons: list[str] = []

    if db["amount_eur"] > AUTO_APPROVE_MAX_EUR:
        risk_flags.append(f"HIGH_AMOUNT_EUR ({db['amount_eur']:.2f} > {AUTO_APPROVE_MAX_EUR:.2f})")
        citations.append("NP-RSK-1.1")
        reasons.append(f"Importe ({db['amount_eur']:.2f} EUR) supera el límite automático de 250,00 EUR.")

    if db["risk_score"] >= HIGH_RISK_SCORE_THRESHOLD:
        risk_flags.append(f"HIGH_RISK_SCORE ({db['risk_score']})")
        citations.append("NP-RSK-1.2")
        reasons.append(f"Índice de riesgo elevado ({db['risk_score']} >= {HIGH_RISK_SCORE_THRESHOLD}).")

    if db["disputes_last_90d"] >= REPEAT_DISPUTE_90D_THRESHOLD:
        risk_flags.append(f"REPEAT_DISPUTER_90D ({db['disputes_last_90d']})")
        citations.append("NP-RSK-1.3")
        reasons.append(f"Reincidencia en los últimos 90 días ({db['disputes_last_90d']} disputas >= 3).")

    if not db["kyc_verified"]:
        risk_flags.append("KYC_UNVERIFIED")
        citations.append("NP-RSK-1.4")
        reasons.append("La cuenta tiene la verificación de identidad (KYC) pendiente.")

    if risk_flags:
        return {
            "risk_flags": risk_flags,
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": citations,
            "force_reason": " ".join(reasons),
        }

    # Passed all deterministic checks -> proceed to LLM policy resolution
    return {
        "risk_flags": [],
        "force_decision": None,
        "force_citations": [],
        "force_reason": None,
    }


def escalate_human(state: TriageState) -> dict[str, Any]:
    """Terminal node for guardrail or deterministic escalations (zero extra LLM cost)."""
    extraction = state.get("extraction")
    is_guardrail = bool(extraction and extraction.prompt_injection_detected)
    tx_id = _resolve_tx_id(state)

    if is_guardrail:
        customer_msg = (
            "Hemos registrado tu solicitud y la hemos derivado a nuestro equipo especializado "
            "de Seguridad y Disputas para su revisión manual. Te contactaremos en breve."
        )
    elif state.get("db_context") is None:
        customer_msg = (
            "No hemos podido localizar la operación indicada con los datos facilitados. "
            "Hemos derivado tu caso a un analista para verificar la referencia y ayudarte cuanto antes."
        )
    else:
        customer_msg = (
            "Hemos recibido tu reclamación y, conforme a las políticas de revisión de NovaPay, "
            "tu caso ha sido asignado a un analista senior de disputas para su verificación manual. "
            "Recibirás una actualización dentro de nuestro plazo de atención."
        )

    decision = TriageDecision(
        decision="ESCALATE_HUMAN",
        decided_by="guardrail" if is_guardrail else "deterministic_rule",
        transaction_id=tx_id,
        citations=state.get("force_citations", []),
        risk_flags=state.get("risk_flags", []),
        internal_reasoning=state.get("force_reason") or "Escalado por regla determinista.",
        customer_response=customer_msg,
    )
    return {"final_decision": decision}


def deterministic_reject(state: TriageState) -> dict[str, Any]:
    """Terminal node for deterministic rejections (pending / refunded / already disputed)."""
    tx_id = _resolve_tx_id(state)
    flags = state.get("risk_flags", [])

    if "STATUS_PENDING_HOLD" in flags:
        customer_msg = (
            "La operación indicada figura actualmente como una retención o preautorización pendiente "
            "de liquidación. No es posible abrir una disputa hasta que el cargo se liquide; si el comercio "
            "no lo confirma, la retención se liberará automáticamente en los próximos días laborables."
        )
    elif "ALREADY_REFUNDED" in flags:
        customer_msg = (
            "Según nuestros registros, esta transacción ya ha sido reembolsada anteriormente, "
            "por lo que no procede abrir una nueva reclamación de devolución."
        )
    else:
        customer_msg = (
            "Esta operación ya cuenta con un expediente de disputa registrado en nuestro sistema, "
            "por lo que no es posible abrir una segunda reclamación duplicada sobre el mismo cargo."
        )

    decision = TriageDecision(
        decision="AUTO_REJECT",
        decided_by="deterministic_rule",
        transaction_id=tx_id,
        citations=state.get("force_citations", []),
        risk_flags=flags,
        internal_reasoning=state.get("force_reason") or "Rechazado por regla determinista.",
        customer_response=customer_msg,
    )
    return {"final_decision": decision}


def resolve_ticket(state: TriageState, ai_client: AIClient) -> dict[str, Any]:
    """Node 4 (LLM policy reasoning): cross DB facts + Hybrid RAG chunks into a strict decision."""
    chunks = state.get("retrieved_chunks", [])
    valid_clause_ids = {c["clause_id"] for c in chunks}

    policy_context = "\n\n---\n\n".join(
        f"[{c['citation']}]\n{c['content']}" for c in chunks
    )
    db_context_str = json.dumps(state.get("db_context"), ensure_ascii=False, indent=2)

    llm_out = ai_client.run_structured(
        prompt_name="resolve_v1",
        variables={
            "ticket_text": state["ticket_text"],
            "db_context": db_context_str,
            "policy_context": policy_context,
        },
        response_schema=LLMResolution,
        trace_metadata={"node": "resolve_ticket"},
    )

    # Defense-in-depth: strip any hallucinated clause ID not present in retrieved chunks
    verified_citations = [c for c in llm_out.citations if c in valid_clause_ids]

    decision = TriageDecision(
        decision=llm_out.decision,
        decided_by="llm_policy",
        transaction_id=_resolve_tx_id(state),
        citations=verified_citations,
        risk_flags=state.get("risk_flags", []),
        internal_reasoning=llm_out.internal_reasoning,
        customer_response=llm_out.customer_response,
    )
    return {"final_decision": decision}
