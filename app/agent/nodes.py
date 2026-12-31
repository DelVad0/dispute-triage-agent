"""LangGraph node implementations (LLM extraction/resolution, deterministic risk rules, HITL & memory)."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from google.genai import types
from langgraph.types import interrupt

from app.agent.schemas import (
    FollowUpReply,
    LLMResolution,
    TicketExtraction,
    TriageDecision,
)
from app.agent.state import TriageState
from app.agent.tools import (
    execute_card_freeze,
    get_fraud_telemetry,
    issue_provisional_credit,
)
from app.core.ai_client import AIClient, AIClientUnavailableError
from app.db.repository import find_transaction_context
from app.memory.store import retrieve_customer_memories, save_customer_memory
from app.rag.retriever import retrieve_policies

# Deterministic policy thresholds (NovaPay Risk Guidelines NP-RSK-1.1..1.4)
AUTO_APPROVE_MAX_EUR = 250.00
HIGH_RISK_SCORE_THRESHOLD = 75
REPEAT_DISPUTE_90D_THRESHOLD = 3


def _format_history(messages: list[dict[str, str]] | None) -> str:
    """Format short-term multi-turn conversation history for LLM prompts."""
    if not messages:
        return "Sin historial previo (primer turno)."
    lines = []
    for msg in messages:
        role_label = "Cliente" if msg.get("role") == "user" else "Agente NovaPay"
        lines.append(f"- {role_label}: {msg.get('content', '')}")
    return "\n".join(lines)


def _format_memories(memories: list[dict[str, Any]] | None) -> str:
    """Format retrieved long-term episodic memories for policy reasoning."""
    if not memories:
        return "Sin disputas previas registradas en la memoria episódica de esta cuenta."
    return "\n".join(f"- {m['summary']}" for m in memories)


def _format_evidence(evidence: dict[str, Any] | None) -> str:
    """Format compact multimodal evidence analysis for policy reasoning."""
    if not evidence:
        return "El cliente no ha adjuntado documentación adicional."
    return json.dumps(evidence, ensure_ascii=False, indent=2)


def guardrail_and_extract(state: TriageState, ai_client: AIClient) -> dict[str, Any]:
    """Node 1: Detect text/visual prompt injection and extract hints + clean RAG query."""
    user_turn = [{"role": "user", "content": state["ticket_text"]}]
    next_turn = int(state.get("turn_count") or 0) + 1

    # Visual / document prompt-injection defense before running downstream nodes
    evidence = state.get("evidence_analysis")
    if evidence and evidence.get("evidence_unavailable"):
        fname = evidence.get("filename") or "archivo adjunto"
        return {
            "messages": user_turn,
            "turn_count": next_turn,
            "extraction": TicketExtraction(
                intent="new_dispute",
                dispute_category="other",
                search_query="revision manual documento adjunto",
                prompt_injection_detected=False,
            ),
            "db_context": None,
            "retrieved_chunks": [],
            "customer_memories": [],
            "evidence_analysis": None,
            "tools_called": [],
            "pending_action": None,
            "risk_flags": ["EVIDENCE_LLM_UNAVAILABLE"],
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": ["NP-RSK-2.1"],
            "force_reason": (
                f"Degradación controlada (fail-safe): análisis documental multimodal "
                f"temporalmente no disponible para '{fname}'."
            ),
        }
    if evidence and evidence.get("prompt_injection_detected"):
        fname = evidence.get("filename") or "archivo adjunto"
        summary = evidence.get("summary") or "Sin resumen disponible."
        flags_str = ", ".join(evidence.get("red_flags") or [])
        extra = f" Alertas: {flags_str}." if flags_str else ""
        return {
            "messages": user_turn,
            "turn_count": next_turn,
            "extraction": TicketExtraction(
                intent="new_dispute",
                dispute_category="risk",
                search_query="manipulacion ingenieria social seguridad",
                prompt_injection_detected=True,
                injection_reason=f"Intento de inyección de instrucciones detectado en '{fname}'.",
            ),
            "db_context": None,
            "retrieved_chunks": [],
            "customer_memories": [],
            "evidence_analysis": None,
            "tools_called": [],
            "pending_action": None,
            "risk_flags": ["VISUAL_PROMPT_INJECTION_DETECTED"],
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": ["NP-RSK-2.1"],
            "force_reason": (
                f"Posible inyección de instrucciones detectada en '{fname}': {summary}{extra}"
            ),
        }

    history_str = _format_history(state.get("messages"))
    try:
        extraction = ai_client.run_structured(
            prompt_name="extract_v1",
            variables={
                "conversation_history": history_str,
                "ticket_text": state["ticket_text"],
            },
            response_schema=TicketExtraction,
            trace_metadata={"node": "guardrail_and_extract"},
        )
    except AIClientUnavailableError as exc:
        return {
            "messages": user_turn,
            "turn_count": next_turn,
            "extraction": TicketExtraction(
                intent="new_dispute",
                dispute_category="other",
                search_query="revision manual incidencia tecnica",
                prompt_injection_detected=False,
            ),
            "db_context": None,
            "retrieved_chunks": [],
            "customer_memories": [],
            "tools_called": [],
            "pending_action": None,
            "risk_flags": ["LLM_UNAVAILABLE_FALLBACK"],
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": ["NP-RSK-2.1"],
            "force_reason": f"Degradación controlada (fail-safe): servicio de IA temporalmente no disponible ({exc}).",
        }

    if extraction.prompt_injection_detected:
        return {
            "messages": user_turn,
            "turn_count": next_turn,
            "extraction": extraction,
            "db_context": None,
            "retrieved_chunks": [],
            "customer_memories": [],
            "tools_called": [],
            "pending_action": None,
            "risk_flags": ["PROMPT_INJECTION_DETECTED"],
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": ["NP-RSK-2.1"],
            "force_reason": extraction.injection_reason
            or "Posible intento de manipulación o ingeniería social detectado.",
        }
    return {
        "messages": user_turn,
        "turn_count": next_turn,
        "extraction": extraction,
        "tools_called": [],
        "pending_action": None,
        "force_decision": None,
        "force_citations": [],
        "force_reason": None,
    }


def _resolve_tx_id(state: TriageState) -> str | None:
    """Return resolved transaction_id from DB lookup or LLM extraction."""
    db = state.get("db_context")
    if db and db.get("transaction_id"):
        return db["transaction_id"]
    extraction = state.get("extraction")
    return extraction.transaction_id if extraction else None


def gather_context(state: TriageState) -> dict[str, Any]:
    """Node 2: Fetch PostgreSQL facts + Hybrid RAG clauses + Long-Term memories in parallel."""
    extraction = state["extraction"]
    account_id = state.get("account_id")
    evidence = state.get("evidence_analysis") or {}

    # Fallback to merchant/amount detected inside an uploaded receipt or email screenshot
    merchant_hint = extraction.merchant_hint or evidence.get("merchant_name_detected")
    amount_hint = (
        extraction.amount_hint
        if extraction.amount_hint is not None
        else evidence.get("amount_detected")
    )

    with ThreadPoolExecutor(max_workers=3) as pool:
        db_future = pool.submit(
            find_transaction_context,
            transaction_id=extraction.transaction_id,
            account_id=account_id,
            merchant_hint=merchant_hint,
            amount_hint=amount_hint,
        )
        rag_future = pool.submit(retrieve_policies, query=extraction.search_query, top_k=5)
        mem_future = pool.submit(
            retrieve_customer_memories,
            account_id=account_id,
            query=f"{extraction.search_query} {state['ticket_text']}",
            top_k=3,
        )
        db_context = db_future.result()
        rag_error: Exception | None = None
        try:
            chunks = rag_future.result()
        except Exception as exc:
            chunks = []
            rag_error = exc
        memories = mem_future.result()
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

    serialized_memories = [
        {
            "id": m.id,
            "thread_id": m.thread_id,
            "transaction_id": m.transaction_id,
            "decision": m.decision,
            "decided_by": m.decided_by,
            "summary": m.summary,
            "similarity": m.similarity,
        }
        for m in memories
    ]

    result: dict[str, Any] = {
        "db_context": db_context,
        "retrieved_chunks": serialized_chunks,
        "customer_memories": serialized_memories,
    }
    if rag_error is not None:
        result["risk_flags"] = ["RAG_UNAVAILABLE_FALLBACK"]
        result["force_decision"] = "ESCALATE_HUMAN"
        result["force_citations"] = ["NP-RSK-2.1"]
        result["force_reason"] = (
            f"Degradación controlada (fail-safe): búsqueda de políticas temporalmente no disponible ({rag_error})."
        )
    return result


def risk_check(state: TriageState) -> dict[str, Any]:
    """Node 3 (100% DETERMINISTIC Python, 0 LLM): enforce hard NovaPay risk & status rules."""
    if state.get("force_decision") == "ESCALATE_HUMAN":
        return {
            "risk_flags": state.get("risk_flags", []),
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": state.get("force_citations", ["NP-RSK-2.1"]),
            "force_reason": state.get("force_reason")
            or "Degradación controlada (fail-safe): escalado a revisión humana.",
        }
    db = state.get("db_context")

    if db is None:
        return {
            "risk_flags": ["TRANSACTION_NOT_FOUND"],
            "force_decision": "ESCALATE_HUMAN",
            "force_citations": ["NP-RSK-2.1"],
            "force_reason": "No se ha encontrado la transacción indicada en los registros de NovaPay.",
        }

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

    return {
        "risk_flags": [],
        "force_decision": None,
        "force_citations": [],
        "force_reason": None,
    }


def escalate_human(state: TriageState) -> dict[str, Any]:
    """Prepare structured escalation packet before pausing in `human_review`."""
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
    return {
        "messages": [{"role": "assistant", "content": customer_msg}],
        "final_decision": decision,
    }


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
    save_customer_memory(
        account_id=state.get("account_id"),
        thread_id=state.get("thread_id", "unknown"),
        decision=decision,
        db_context=state.get("db_context"),
    )
    return {
        "messages": [{"role": "assistant", "content": customer_msg}],
        "final_decision": decision,
    }


def _build_resolve_tool_declarations() -> list[types.FunctionDeclaration]:
    return [
        types.FunctionDeclaration(
            name="get_fraud_telemetry",
            description=(
                "Consulta señales antifraude (IP, país, dispositivo reconocido y Compelling Evidence 3.0) "
                "para una transacción. Úsala SOLO en reclamaciones de fraude u operación no autorizada."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "transaction_id": types.Schema(
                        type=types.Type.STRING,
                        description="Identificador de la transacción (ej. TXN-9003).",
                    ),
                },
                required=["transaction_id"],
            ),
        ),
        types.FunctionDeclaration(
            name="issue_provisional_credit",
            description=(
                "Registra el abono provisional en el sistema cuando la disputa cumple todos los criterios "
                "para AUTO_APPROVE (importe máximo 250.00 EUR)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "transaction_id": types.Schema(type=types.Type.STRING),
                    "amount_eur": types.Schema(type=types.Type.NUMBER),
                    "clause_id": types.Schema(
                        type=types.Type.STRING,
                        description="Cláusula de política aplicable (ej. NP-FRD-2.1 o NP-DUP-2.1).",
                    ),
                    "reason": types.Schema(type=types.Type.STRING),
                },
                required=["transaction_id", "amount_eur", "clause_id", "reason"],
            ),
        ),
        types.FunctionDeclaration(
            name="request_card_freeze",
            description=(
                "Propone el bloqueo preventivo permanente de la tarjeta comprometida previa confirmación "
                "del cliente (Customer-in-the-Loop). Úsala SOLO al aprobar fraude no autorizado (NP-FRD-5.1)."
            ),
            parameters=types.Schema(
                type=types.Type.OBJECT,
                properties={
                    "transaction_id": types.Schema(type=types.Type.STRING),
                    "reason": types.Schema(
                        type=types.Type.STRING,
                        description="Motivo claro para mostrar al cliente antes de confirmar el bloqueo.",
                    ),
                },
                required=["transaction_id", "reason"],
            ),
        ),
    ]


def resolve_ticket(state: TriageState, ai_client: AIClient) -> dict[str, Any]:
    """Node 4 (LLM policy reasoning + bounded Tool Calling): cross DB facts + RAG + memory."""
    chunks = state.get("retrieved_chunks", [])
    valid_clause_ids = {c["clause_id"] for c in chunks}

    policy_context = "\n\n---\n\n".join(
        f"[{c['citation']}]\n{c['content']}" for c in chunks
    )
    db_ctx = state.get("db_context") or {}
    db_context_str = json.dumps(state.get("db_context"), ensure_ascii=False, indent=2)

    variables = {
        "conversation_history": _format_history(state.get("messages")),
        "ticket_text": state["ticket_text"],
        "db_context": db_context_str,
        "memory_context": _format_memories(state.get("customer_memories")),
        "evidence_context": _format_evidence(state.get("evidence_analysis")),
        "policy_context": policy_context,
    }

    staged_freeze: dict[str, Any] = {"pending": None}
    account_id = state.get("account_id") or db_ctx.get("account_id") or ""
    thread_id = state.get("thread_id", "unknown")

    def _handle_telemetry(args: dict[str, Any]) -> dict[str, Any]:
        return get_fraud_telemetry(str(args.get("transaction_id") or _resolve_tx_id(state) or ""))

    def _handle_credit(args: dict[str, Any]) -> dict[str, Any]:
        return issue_provisional_credit(
            account_id=account_id,
            thread_id=thread_id,
            transaction_id=str(args.get("transaction_id") or _resolve_tx_id(state) or ""),
            amount_eur=float(args.get("amount_eur") or db_ctx.get("amount_eur") or 0.0),
            clause_id=str(args.get("clause_id") or "NP-DUP-2.1"),
            reason=str(args.get("reason") or "Abono provisional aprobado por política."),
        )

    def _handle_freeze_request(args: dict[str, Any]) -> dict[str, Any]:
        tx_id = str(args.get("transaction_id") or _resolve_tx_id(state) or "")
        reason = str(
            args.get("reason")
            or "Se ha detectado una operación no autorizada en entorno online sin autenticación 3DS."
        )
        staged_freeze["pending"] = {
            "type": "CONFIRM_ACTION",
            "action_type": "FREEZE_CARD",
            "transaction_id": tx_id,
            "merchant_name": db_ctx.get("merchant_name"),
            "amount_eur": db_ctx.get("amount_eur"),
            "reason": reason,
            "title": "Confirmar bloqueo preventivo de tarjeta",
            "question": (
                "Por seguridad (cláusula NP-FRD-5.1), recomendamos bloquear permanentemente tu tarjeta "
                "comprometida y emitir una nueva. ¿Confirmas que procedamos con el bloqueo ahora?"
            ),
        }
        return {
            "status": "STAGED_FOR_CUSTOMER_CONFIRMATION",
            "message": "Acción en espera de confirmación explícita del cliente (Sí / No).",
        }

    tools_called: list[dict[str, Any]] = []
    try:
        if hasattr(ai_client, "run_with_tools"):
            llm_out, tools_called = ai_client.run_with_tools(
                prompt_name="resolve_v1",
                variables=variables,
                response_schema=LLMResolution,
                tool_declarations=_build_resolve_tool_declarations(),
                tool_handlers={
                    "get_fraud_telemetry": _handle_telemetry,
                    "issue_provisional_credit": _handle_credit,
                    "request_card_freeze": _handle_freeze_request,
                },
                max_tool_steps=3,
                trace_metadata={"node": "resolve_ticket"},
            )
        else:
            llm_out = ai_client.run_structured(
                prompt_name="resolve_v1",
                variables=variables,
                response_schema=LLMResolution,
                trace_metadata={"node": "resolve_ticket"},
            )
    except AIClientUnavailableError as exc:
        fallback_msg = (
            "Hemos registrado tu reclamación correctamente. En este momento nuestro sistema "
            "automático de evaluación está experimentando una incidencia temporal, por lo que "
            "hemos derivado tu caso a un analista de disputas para que lo revise personalmente cuanto antes."
        )
        fallback_decision = TriageDecision(
            decision="ESCALATE_HUMAN",
            decided_by="guardrail",
            transaction_id=_resolve_tx_id(state),
            citations=[],
            risk_flags=[*state.get("risk_flags", []), "LLM_UNAVAILABLE_FALLBACK"],
            internal_reasoning=f"Degradación controlada (fail-safe): Vertex AI no disponible ({exc}).",
            customer_response=fallback_msg,
        )
        return {
            "messages": [{"role": "assistant", "content": fallback_msg}],
            "tools_called": tools_called,
            "pending_action": None,
            "final_decision": fallback_decision,
        }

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

    # Only stage card freeze when the decision is actually AUTO_APPROVE
    pending_action = staged_freeze["pending"] if decision.decision == "AUTO_APPROVE" else None

    # Persist to long-term episodic memory immediately only if NOT pausing for HITL / confirmation
    if decision.decision != "ESCALATE_HUMAN" and pending_action is None:
        save_customer_memory(
            account_id=state.get("account_id"),
            thread_id=thread_id,
            decision=decision,
            db_context=state.get("db_context"),
        )

    return {
        "messages": [{"role": "assistant", "content": llm_out.customer_response}],
        "tools_called": tools_called,
        "pending_action": pending_action,
        "final_decision": decision,
    }


def confirm_action(state: TriageState) -> dict[str, Any]:
    """Node 7 (Customer-in-the-Loop): pause via `interrupt()` before executing FREEZE_CARD.

    Zero LLM calls on resume! Executes `execute_card_freeze` in PostgreSQL only after
    the customer clicks 'Sí' (`confirmed=True`) or records the decline if 'No' (`confirmed=False`).
    """
    pending = state.get("pending_action") or {}
    prior: TriageDecision = state["final_decision"]

    # Pause here until customer responds via POST /disputes/{thread_id}/confirm-action
    user_choice: dict[str, Any] = interrupt(pending)
    confirmed = bool(user_choice.get("confirmed", False))

    account_id = state.get("account_id") or (state.get("db_context") or {}).get("account_id") or ""
    thread_id = state.get("thread_id", "unknown")
    tx_id = pending.get("transaction_id") or prior.transaction_id
    reason = str(pending.get("reason") or "Bloqueo preventivo tras fraude online confirmado.")

    action_result = execute_card_freeze(
        account_id=account_id,
        thread_id=thread_id,
        transaction_id=tx_id,
        reason=reason,
        confirmed=confirmed,
    )

    if confirmed:
        user_msg = "Sí, confirmo bloquear mi tarjeta por seguridad."
        assistant_msg = (
            "Confirmado: hemos bloqueado permanentemente tu tarjeta comprometida y hemos iniciado "
            "la emisión automática de una nueva tarjeta. Tu abono provisional sigue aprobado."
        )
        note = "Cliente confirmó el bloqueo preventivo de la tarjeta (FREEZE_CARD ejecutado)."
    else:
        user_msg = "No, prefiero mantener mi tarjeta activa por ahora."
        assistant_msg = (
            "Entendido: hemos mantenido tu tarjeta activa por el momento conforme a tu indicación. "
            "Te recomendamos bloquearla desde la app de NovaPay en cuanto puedas para evitar nuevos cargos no autorizados."
        )
        note = "Cliente declinó el bloqueo preventivo inmediato de la tarjeta (FREEZE_CARD_DECLINED)."

    updated = prior.model_copy(
        update={
            "internal_reasoning": f"{prior.internal_reasoning}\n\n[Confirmación cliente]: {note}",
            "customer_response": assistant_msg,
        }
    )

    save_customer_memory(
        account_id=account_id,
        thread_id=thread_id,
        decision=updated,
        db_context=state.get("db_context"),
    )

    existing_tools = list(state.get("tools_called") or [])
    existing_tools.append(
        {
            "name": "execute_card_freeze",
            "args": {"transaction_id": tx_id, "confirmed": confirmed},
            "result": action_result,
        }
    )

    return {
        "messages": [
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": assistant_msg},
        ],
        "tools_called": existing_tools,
        "pending_action": None,
        "final_decision": updated,
    }


def human_review(state: TriageState) -> dict[str, Any]:
    """Node 5 (Human-in-the-Loop): pause graph via `interrupt()` until an analyst decides."""
    prior: TriageDecision = state["final_decision"]
    db = state.get("db_context") or {}

    review_packet = {
        "status": "PENDING_HUMAN_REVIEW",
        "transaction_id": prior.transaction_id,
        "merchant_name": db.get("merchant_name"),
        "amount_eur": db.get("amount_eur"),
        "decided_by": prior.decided_by,
        "citations": prior.citations,
        "risk_flags": prior.risk_flags,
        "past_memories": [m["summary"] for m in state.get("customer_memories", [])],
        "evidence_analysis": state.get("evidence_analysis"),
        "internal_reasoning": prior.internal_reasoning,
    }

    analyst_input: dict[str, Any] = interrupt(review_packet)

    action = str(analyst_input.get("action", "")).strip().upper()
    analyst_notes = str(analyst_input.get("analyst_notes", "")).strip()

    if action == "APPROVE":
        final_decision_type = "HUMAN_APPROVED"
        customer_msg = (
            "Tras la revisión manual de tu expediente por parte de nuestro equipo senior de "
            "Disputas y Riesgo, hemos aprobado tu solicitud de reembolso. "
            "El abono se reflejará en tu cuenta en los próximos días laborables."
        )
    else:
        final_decision_type = "HUMAN_REJECTED"
        customer_msg = (
            "Tras la revisión manual de tu expediente por parte de nuestro equipo senior de "
            "Disputas y Riesgo, lamentamos informarte de que no procede la aprobación del reembolso "
            "conforme a las políticas aplicables de NovaPay."
        )

    combined_reasoning = (
        f"{prior.internal_reasoning}\n\n"
        f"[Resolución Analista Humano — {final_decision_type}]: {analyst_notes or 'Sin notas adicionales.'}"
    )

    updated = TriageDecision(
        decision=final_decision_type,
        decided_by="human_analyst",
        transaction_id=prior.transaction_id,
        citations=prior.citations,
        risk_flags=prior.risk_flags,
        internal_reasoning=combined_reasoning,
        customer_response=customer_msg,
        analyst_notes=analyst_notes or None,
    )

    # Persist human-resolved episode + analyst notes into long-term episodic memory
    save_customer_memory(
        account_id=state.get("account_id"),
        thread_id=state.get("thread_id", "unknown"),
        decision=updated,
        db_context=state.get("db_context"),
    )

    return {
        "messages": [{"role": "assistant", "content": customer_msg}],
        "final_decision": updated,
    }


def answer_followup(state: TriageState, ai_client: AIClient) -> dict[str, Any]:
    """Node 6 (Conversational Follow-up): answer status/clarification questions on an existing case.

    Preserves the resolved `final_decision` (decision, decided_by, transaction_id, citations,
    risk_flags, analyst_notes) without re-running `risk_check` or opening a redundant HITL pause.
    """
    prior: TriageDecision = state["final_decision"]
    decision_summary = json.dumps(
        {
            "decision": prior.decision,
            "decided_by": prior.decided_by,
            "transaction_id": prior.transaction_id,
            "citations": prior.citations,
            "previous_customer_response": prior.customer_response,
        },
        ensure_ascii=False,
        indent=2,
    )
    db_context_str = json.dumps(state.get("db_context"), ensure_ascii=False, indent=2)

    try:
        reply = ai_client.run_structured(
            prompt_name="followup_v1",
            variables={
                "conversation_history": _format_history(state.get("messages")),
                "current_decision": decision_summary,
                "db_context": db_context_str,
                "ticket_text": state["ticket_text"],
            },
            response_schema=FollowUpReply,
            trace_metadata={"node": "answer_followup"},
        )
        customer_msg = reply.customer_response
    except AIClientUnavailableError:
        friendly_status = {
            "AUTO_APPROVE": "aprobado",
            "HUMAN_APPROVED": "aprobado por un especialista",
            "AUTO_REJECT": "cerrado como no procedente",
            "HUMAN_REJECTED": "cerrado tras revisión manual",
            "ESCALATE_HUMAN": "en revisión por un especialista",
        }.get(prior.decision, "registrado")
        customer_msg = (
            f"Tu expediente figura actualmente como {friendly_status}. "
            "En este momento tenemos una incidencia temporal para generar una respuesta detallada; "
            "si necesitas más información, un analista de NovaPay revisará tu consulta cuanto antes."
        )

    updated = prior.model_copy(update={"customer_response": customer_msg})
    return {
        "messages": [{"role": "assistant", "content": customer_msg}],
        "final_decision": updated,
    }
