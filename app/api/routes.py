"""FastAPI route handlers for UI, health checks, dispute triage, and HITL analyst review."""

from __future__ import annotations

import json
import queue
import threading
import time
import uuid
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse, StreamingResponse
from langgraph.types import Command

from app.agent.schemas import EvidenceAnalysis, TriageDecision
from app.core.ai_client import AIClientUnavailableError
from app.api.schemas import (
    ChatMessage,
    ConfirmActionRequest,
    HealthResponse,
    HumanReviewRequest,
    ReviewStatus,
    TriageRequest,
    TriageResponse,
)
from app.core.rate_limit import enforce_triage_rate_limit
from app.db.repository import list_demo_accounts
from app.memory.store import list_customer_memories

router = APIRouter()
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"
STATIC_INDEX_PATH = STATIC_DIR / "index.html"
STATIC_CHAT_PATH = STATIC_DIR / "chat.html"


def _build_triage_response(
    thread_id: str,
    decision: TriageDecision,
    requires_human_review: bool,
    review_status: ReviewStatus,
    latency_ms: int,
    messages: list[dict] | None = None,
    customer_memories: list[dict] | None = None,
    turn_count: int | None = None,
    requires_user_confirmation: bool = False,
    pending_action: dict | None = None,
    tools_called: list[dict] | None = None,
    evidence_analysis: dict | None = None,
) -> TriageResponse:
    resolved_turns = (
        int(turn_count)
        if turn_count is not None
        else max(1, sum(1 for m in (messages or []) if m.get("role") == "user"))
    )
    memories_used = [m["summary"] for m in (customer_memories or []) if "summary" in m]
    chat_messages = [
        ChatMessage(role=m["role"], content=m["content"])
        for m in (messages or [])
        if m.get("role") in ("user", "assistant") and "content" in m
    ]
    return TriageResponse(
        thread_id=thread_id,
        decision=decision.decision,
        decided_by=decision.decided_by,
        requires_human_review=requires_human_review,
        requires_user_confirmation=requires_user_confirmation,
        review_status=review_status,
        pending_action=pending_action,
        tools_called=list(tools_called or []),
        transaction_id=decision.transaction_id,
        citations=decision.citations,
        risk_flags=decision.risk_flags,
        internal_reasoning=decision.internal_reasoning,
        customer_response=decision.customer_response,
        analyst_notes=decision.analyst_notes,
        turn_count=resolved_turns,
        messages=chat_messages,
        memories_used=memories_used,
        evidence_analysis=evidence_analysis,
        latency_ms=latency_ms,
    )


def _analyze_attachment(payload: TriageRequest, ai_client) -> dict | None:
    """Analyze an uploaded image/PDF via Vertex AI multimodal before graph execution.

    Raw bytes are discarded immediately after structured extraction so PostgresSaver
    checkpoints stay lightweight and never store multi-MB blobs.
    """
    if payload.attachment is None:
        return None
    try:
        analysis = ai_client.run_multimodal_structured(
            prompt_name="evidence_v1",
            variables={
                "filename": payload.attachment.filename,
                "ticket_text": payload.ticket_text,
            },
            file_bytes=payload.attachment.to_bytes(),
            mime_type=payload.attachment.mime_type,
            response_schema=EvidenceAnalysis,
            trace_metadata={"node": "analyze_evidence", "filename": payload.attachment.filename},
        )
        data = analysis.model_dump(mode="json")
    except AIClientUnavailableError:
        data = {
            "document_type": "unreadable",
            "merchant_name_detected": None,
            "amount_detected": None,
            "date_detected": None,
            "proves_prior_merchant_contact": False,
            "supports_customer_claim": False,
            "prompt_injection_detected": False,
            "summary": "El servicio de análisis documental no está disponible temporalmente; requiere revisión manual.",
            "red_flags": ["EVIDENCE_LLM_UNAVAILABLE"],
            "evidence_unavailable": True,
        }
    data["filename"] = payload.attachment.filename
    data["mime_type"] = payload.attachment.mime_type
    return data


@router.get("/", include_in_schema=False)
def serve_ui() -> FileResponse:
    """Serve the interactive NovaPay Analyst & Debug Console UI."""
    if not STATIC_INDEX_PATH.exists():
        raise HTTPException(status_code=404, detail="UI bundle not found")
    return FileResponse(STATIC_INDEX_PATH, media_type="text/html; charset=utf-8")


@router.get("/chat", include_in_schema=False)
def serve_customer_chat() -> FileResponse:
    """Serve the customer-facing NovaPay mobile/web chat experience."""
    if not STATIC_CHAT_PATH.exists():
        raise HTTPException(status_code=404, detail="Customer chat UI not found")
    return FileResponse(STATIC_CHAT_PATH, media_type="text/html; charset=utf-8")


@router.get("/demo/accounts", tags=["demo"])
def get_demo_accounts(request: Request) -> dict:
    """Return demo customer accounts and transactions so the UI can explore realistic scenarios."""
    return {"accounts": list_demo_accounts(request.app.state.settings)}


@router.get("/accounts/{account_id}/memories", tags=["memory"])
def get_account_memories(account_id: str, request: Request, limit: int = 10) -> dict:
    """Inspect persisted long-term episodic memories for a customer account."""
    return {
        "account_id": account_id.strip().upper(),
        "memories": list_customer_memories(
            account_id=account_id,
            limit=limit,
            settings=request.app.state.settings,
        ),
    }


@router.get("/health", response_model=HealthResponse, tags=["ops"])
def health_check(request: Request) -> HealthResponse:
    """Verify API process and PostgreSQL connectivity (used by Cloud Run probes)."""
    settings = request.app.state.settings
    pool = request.app.state.db_pool

    try:
        with pool.connection() as conn:
            conn.execute("SELECT 1")
        db_status = "connected"
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Database unavailable: {exc}",
        ) from exc

    return HealthResponse(
        status="ok",
        database=db_status,
        model=settings.llm_model,
        langfuse_enabled=settings.langfuse_enabled,
    )


@router.post(
    "/disputes/triage",
    response_model=TriageResponse,
    tags=["disputes"],
    dependencies=[Depends(enforce_triage_rate_limit)],
)
def triage_dispute(payload: TriageRequest, request: Request) -> TriageResponse:
    """Run the LangGraph dispute triage workflow for a customer ticket.

    If the case escalates to human review, LangGraph pauses at `human_review` via
    `interrupt()`, persists the checkpoint in PostgreSQL, and returns
    `requires_human_review=True` (`review_status="PENDING_HUMAN_REVIEW"`).
    """
    graph = request.app.state.graph
    ai_client = request.app.state.ai_client
    thread_id = payload.thread_id or f"ticket-{uuid.uuid4().hex[:12]}"
    config = {"configurable": {"thread_id": thread_id}}

    if payload.thread_id:
        existing_snap = graph.get_state(config)
        if existing_snap and existing_snap.next:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Thread '{thread_id}' is currently paused at {list(existing_snap.next)} "
                    "and must be resolved via /review or /confirm-action first."
                ),
            )

    start = time.perf_counter()
    with ai_client.start_trace(
        name="dispute_triage_agent",
        input_data={
            "account_id": payload.account_id,
            "ticket_text": payload.ticket_text,
            "thread_id": thread_id,
            "has_attachment": payload.attachment is not None,
        },
        metadata={"thread_id": thread_id, "source": "fastapi"},
    ) as parent_span:
        evidence_dict = _analyze_attachment(payload, ai_client)
        invoke_input: dict = {
            "thread_id": thread_id,
            "account_id": payload.account_id,
            "ticket_text": payload.ticket_text,
        }
        if evidence_dict is not None:
            invoke_input["evidence_analysis"] = evidence_dict

        final_state = graph.invoke(
            invoke_input,
            config={"configurable": {"thread_id": thread_id}},
        )
        decision: TriageDecision = final_state["final_decision"]
        is_paused = bool(final_state.get("__interrupt__"))
        pending_action = final_state.get("pending_action") if is_paused else None
        is_user_confirm = is_paused and pending_action is not None
        is_analyst_review = is_paused and not is_user_confirm

        if is_user_confirm:
            review_status: ReviewStatus = "PENDING_USER_CONFIRMATION"
        elif is_analyst_review:
            review_status = "PENDING_HUMAN_REVIEW"
        else:
            review_status = "RESOLVED"

        if parent_span is not None:
            parent_span.update(
                output={
                    **decision.model_dump(mode="json"),
                    "review_status": review_status,
                }
            )

    latency_ms = int((time.perf_counter() - start) * 1000)
    return _build_triage_response(
        thread_id=thread_id,
        decision=decision,
        requires_human_review=is_analyst_review,
        requires_user_confirmation=is_user_confirm,
        review_status=review_status,
        pending_action=pending_action,
        tools_called=final_state.get("tools_called"),
        evidence_analysis=final_state.get("evidence_analysis"),
        latency_ms=latency_ms,
        messages=final_state.get("messages"),
        customer_memories=final_state.get("customer_memories"),
        turn_count=final_state.get("turn_count"),
    )


def _sse_event(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.post(
    "/disputes/triage/stream",
    tags=["disputes"],
    dependencies=[Depends(enforce_triage_rate_limit)],
)
def triage_dispute_stream(payload: TriageRequest, request: Request) -> StreamingResponse:
    """Stream real-time, human-friendly progress events (SSE) while LangGraph executes.

    Emits:
      - `event: status` -> `{ "step": "...", "label": "Investigando posible fraude..." }`
      - `event: result` -> full `TriageResponse` JSON payload
      - `event: error`  -> `{ "detail": "..." }` on failure
    """
    graph = request.app.state.graph
    ai_client = request.app.state.ai_client
    thread_id = payload.thread_id or f"ticket-{uuid.uuid4().hex[:12]}"
    config = {"configurable": {"thread_id": thread_id}}

    if payload.thread_id:
        existing_snap = graph.get_state(config)
        if existing_snap and existing_snap.next:
            raise HTTPException(
                status_code=status.HTTP_409_CONFLICT,
                detail=(
                    f"Thread '{thread_id}' is currently paused at {list(existing_snap.next)} "
                    "and must be resolved via /review or /confirm-action first."
                ),
            )

    def event_generator():
        # Run the LangGraph stream + Langfuse trace inside a single worker thread so
        # OpenTelemetry's contextvars attach/detach happen in the exact same Context
        # (Starlette runs each sync-generator next() step in a separate threadpool task).
        events: queue.Queue[str | None] = queue.Queue()

        def _producer() -> None:
            start = time.perf_counter()
            category = "other"

            try:
                with ai_client.start_trace(
                    name="dispute_triage_agent",
                    input_data={
                        "account_id": payload.account_id,
                        "ticket_text": payload.ticket_text,
                        "thread_id": thread_id,
                        "has_attachment": payload.attachment is not None,
                    },
                    metadata={"thread_id": thread_id, "source": "fastapi_sse"},
                ) as parent_span:
                    evidence_dict = None
                    if payload.attachment is not None:
                        events.put(
                            _sse_event(
                                "status",
                                {"step": "evidence", "label": "Revisando el documento adjunto..."},
                            )
                        )
                        evidence_dict = _analyze_attachment(payload, ai_client)

                    events.put(
                        _sse_event("status", {"step": "start", "label": "Analizando tu mensaje..."})
                    )

                    stream_input: dict = {
                        "thread_id": thread_id,
                        "account_id": payload.account_id,
                        "ticket_text": payload.ticket_text,
                    }
                    if evidence_dict is not None:
                        stream_input["evidence_analysis"] = evidence_dict

                    for update in graph.stream(
                        stream_input,
                        config=config,
                        stream_mode="updates",
                    ):
                        if "guardrail_and_extract" in update:
                            node_out = update["guardrail_and_extract"] or {}
                            ext = node_out.get("extraction")
                            if ext is not None:
                                category = getattr(ext, "dispute_category", "other")
                                if getattr(ext, "prompt_injection_detected", False):
                                    events.put(
                                        _sse_event(
                                            "status",
                                            {
                                                "step": "security",
                                                "label": "Aplicando controles de seguridad...",
                                            },
                                        )
                                    )
                                elif getattr(ext, "intent", "new_dispute") == "follow_up_status":
                                    events.put(
                                        _sse_event(
                                            "status",
                                            {
                                                "step": "followup",
                                                "label": "Consultando el estado actual de tu expediente...",
                                            },
                                        )
                                    )
                                else:
                                    events.put(
                                        _sse_event(
                                            "status",
                                            {
                                                "step": "context",
                                                "label": "Localizando tu operación y revisando coberturas...",
                                            },
                                        )
                                    )
                        elif "gather_context" in update:
                            events.put(
                                _sse_event(
                                    "status",
                                    {
                                        "step": "risk",
                                        "label": "Verificando seguridad y condiciones de la cuenta...",
                                    },
                                )
                            )
                        elif "risk_check" in update:
                            node_out = update["risk_check"] or {}
                            if node_out.get("force_decision") is None:
                                label = (
                                    "Investigando posible fraude y verificando señales de seguridad..."
                                    if category == "fraud"
                                    else "Evaluando tu solicitud conforme a las políticas de NovaPay..."
                                )
                                events.put(_sse_event("status", {"step": "resolve", "label": label}))
                            else:
                                events.put(
                                    _sse_event(
                                        "status",
                                        {
                                            "step": "decision",
                                            "label": "Preparando la resolución de tu caso...",
                                        },
                                    )
                                )
                        elif "resolve_ticket" in update:
                            node_out = update["resolve_ticket"] or {}
                            tools = node_out.get("tools_called") or []
                            for tool in tools:
                                tname = tool.get("name")
                                if tname == "get_fraud_telemetry":
                                    events.put(
                                        _sse_event(
                                            "status",
                                            {
                                                "step": "tool_telemetry",
                                                "label": "Comprobando actividad del dispositivo e IP...",
                                            },
                                        )
                                    )
                                elif tname == "issue_provisional_credit":
                                    events.put(
                                        _sse_event(
                                            "status",
                                            {
                                                "step": "tool_credit",
                                                "label": "Tramitando tu abono provisional...",
                                            },
                                        )
                                    )
                                elif tname == "request_card_freeze":
                                    events.put(
                                        _sse_event(
                                            "status",
                                            {
                                                "step": "tool_freeze",
                                                "label": "Preparando confirmación de seguridad de tarjeta...",
                                            },
                                        )
                                    )

                    snapshot = graph.get_state(config)
                    values = snapshot.values
                    decision: TriageDecision = values["final_decision"]
                    next_nodes = snapshot.next or ()
                    is_user_confirm = "confirm_action" in next_nodes
                    is_analyst_review = "human_review" in next_nodes
                    pending_action = values.get("pending_action") if is_user_confirm else None

                    if is_user_confirm:
                        review_status: ReviewStatus = "PENDING_USER_CONFIRMATION"
                    elif is_analyst_review:
                        review_status = "PENDING_HUMAN_REVIEW"
                    else:
                        review_status = "RESOLVED"

                    if parent_span is not None:
                        parent_span.update(
                            output={
                                **decision.model_dump(mode="json"),
                                "review_status": review_status,
                            }
                        )

                latency_ms = int((time.perf_counter() - start) * 1000)
                result = _build_triage_response(
                    thread_id=thread_id,
                    decision=decision,
                    requires_human_review=is_analyst_review,
                    requires_user_confirmation=is_user_confirm,
                    review_status=review_status,
                    pending_action=pending_action,
                    tools_called=values.get("tools_called"),
                    evidence_analysis=values.get("evidence_analysis"),
                    latency_ms=latency_ms,
                    messages=values.get("messages"),
                    customer_memories=values.get("customer_memories"),
                    turn_count=values.get("turn_count"),
                )
                events.put(_sse_event("result", result.model_dump(mode="json")))
            except Exception as exc:
                events.put(_sse_event("error", {"detail": str(exc)}))
            finally:
                events.put(None)

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()

        while True:
            chunk = events.get()
            if chunk is None:
                break
            yield chunk
        worker.join(timeout=1.0)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
        },
    )


@router.post("/disputes/{thread_id}/review", response_model=TriageResponse, tags=["hitl"])
def review_dispute(
    thread_id: str,
    payload: HumanReviewRequest,
    request: Request,
) -> TriageResponse:
    """Resume a paused HITL dispute checkpoint in PostgreSQL with an analyst's decision."""
    graph = request.app.state.graph
    ai_client = request.app.state.ai_client
    config = {"configurable": {"thread_id": thread_id}}

    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No dispute checkpoint found for thread_id '{thread_id}'.",
        )
    if "human_review" not in (snapshot.next or ()):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                f"Dispute '{thread_id}' is not awaiting human analyst review "
                f"(current pause: {list(snapshot.next or ())})."
            ),
        )

    start = time.perf_counter()
    with ai_client.start_trace(
        name="dispute_human_review",
        input_data={
            "thread_id": thread_id,
            "action": payload.action,
            "analyst_notes": payload.analyst_notes,
        },
        metadata={"thread_id": thread_id, "source": "fastapi_hitl"},
    ) as parent_span:
        final_state = graph.invoke(
            Command(
                resume={
                    "action": payload.action,
                    "analyst_notes": payload.analyst_notes,
                }
            ),
            config=config,
        )
        decision: TriageDecision = final_state["final_decision"]
        if parent_span is not None:
            parent_span.update(output=decision.model_dump(mode="json"))

    latency_ms = int((time.perf_counter() - start) * 1000)
    return _build_triage_response(
        thread_id=thread_id,
        decision=decision,
        requires_human_review=False,
        review_status="RESOLVED_BY_HUMAN",
        tools_called=final_state.get("tools_called"),
        evidence_analysis=final_state.get("evidence_analysis"),
        latency_ms=latency_ms,
        messages=final_state.get("messages"),
        customer_memories=final_state.get("customer_memories"),
        turn_count=final_state.get("turn_count"),
    )


@router.post("/disputes/{thread_id}/confirm-action", response_model=TriageResponse, tags=["hitl"])
def confirm_dispute_action(
    thread_id: str,
    payload: ConfirmActionRequest,
    request: Request,
) -> TriageResponse:
    """Resume a paused Customer-in-the-Loop confirmation (`confirm_action`) with Sí/No."""
    graph = request.app.state.graph
    ai_client = request.app.state.ai_client
    config = {"configurable": {"thread_id": thread_id}}

    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No dispute checkpoint found for thread_id '{thread_id}'.",
        )
    if "confirm_action" not in (snapshot.next or ()):
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Dispute '{thread_id}' is not awaiting customer action confirmation.",
        )

    start = time.perf_counter()
    with ai_client.start_trace(
        name="dispute_confirm_action",
        input_data={"thread_id": thread_id, "confirmed": payload.confirmed},
        metadata={"thread_id": thread_id, "source": "fastapi_confirm_action"},
    ) as parent_span:
        final_state = graph.invoke(
            Command(resume={"confirmed": payload.confirmed}),
            config=config,
        )
        decision: TriageDecision = final_state["final_decision"]
        if parent_span is not None:
            parent_span.update(output=decision.model_dump(mode="json"))

    latency_ms = int((time.perf_counter() - start) * 1000)
    return _build_triage_response(
        thread_id=thread_id,
        decision=decision,
        requires_human_review=False,
        requires_user_confirmation=False,
        review_status="RESOLVED",
        pending_action=None,
        tools_called=final_state.get("tools_called"),
        evidence_analysis=final_state.get("evidence_analysis"),
        latency_ms=latency_ms,
        messages=final_state.get("messages"),
        customer_memories=final_state.get("customer_memories"),
        turn_count=final_state.get("turn_count"),
    )


@router.get("/disputes/{thread_id}", response_model=TriageResponse, tags=["hitl"])
def get_dispute_state(thread_id: str, request: Request) -> TriageResponse:
    """Inspect the persisted LangGraph checkpoint state for a given thread_id."""
    graph = request.app.state.graph
    config = {"configurable": {"thread_id": thread_id}}

    snapshot = graph.get_state(config)
    if not snapshot or not snapshot.values or "final_decision" not in snapshot.values:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No dispute state found for thread_id '{thread_id}'.",
        )

    decision: TriageDecision = snapshot.values["final_decision"]
    next_nodes = snapshot.next or ()
    is_user_confirm = "confirm_action" in next_nodes
    is_analyst_review = "human_review" in next_nodes
    pending_action = snapshot.values.get("pending_action") if is_user_confirm else None

    if is_user_confirm:
        review_status: ReviewStatus = "PENDING_USER_CONFIRMATION"
    elif is_analyst_review:
        review_status = "PENDING_HUMAN_REVIEW"
    elif decision.decided_by == "human_analyst":
        review_status = "RESOLVED_BY_HUMAN"
    else:
        review_status = "RESOLVED"

    return _build_triage_response(
        thread_id=thread_id,
        decision=decision,
        requires_human_review=is_analyst_review,
        requires_user_confirmation=is_user_confirm,
        review_status=review_status,
        pending_action=pending_action,
        tools_called=snapshot.values.get("tools_called"),
        latency_ms=0,
        messages=snapshot.values.get("messages"),
        customer_memories=snapshot.values.get("customer_memories"),
        turn_count=snapshot.values.get("turn_count"),
    )
