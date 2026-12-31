"""Offline unit tests for GDPR PII redaction and AIClient retry / fail-safe resilience."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from pydantic import BaseModel

from app.agent.nodes import guardrail_and_extract, resolve_ticket
from app.core.ai_client import AIClient, AIClientUnavailableError
from app.core.pii import redact_pii, redact_value


def test_pii_redacts_luhn_card_iban_dni_nie_email_and_phone():
    raw = (
        "Hola, soy titular con DNI 12345678Z y NIE X1234567L. "
        "Mi tarjeta 4532 0151 1283 0366 y mi cuenta ES91 2100 0418 4502 0005 1332 "
        "tienen un cargo. Escribidme a sofia.navarro@ejemplo.es o al +34 612 345 678."
    )
    res = redact_pii(raw)

    assert res.had_pii is True
    assert "[REDACTED_CARD_****0366]" in res.redacted_text
    assert "[REDACTED_IBAN]" in res.redacted_text
    assert res.redacted_text.count("[REDACTED_DNI_NIE]") == 2
    assert "[REDACTED_EMAIL]" in res.redacted_text
    assert "[REDACTED_PHONE]" in res.redacted_text

    # Raw PII must never remain
    assert "4532 0151 1283" not in res.redacted_text
    assert "2100 0418 4502" not in res.redacted_text
    assert "12345678Z" not in res.redacted_text
    assert "X1234567L" not in res.redacted_text
    assert "sofia.navarro@ejemplo.es" not in res.redacted_text
    assert "612 345 678" not in res.redacted_text

    assert res.findings == {"iban": 1, "card": 1, "email": 1, "dni_nie": 2, "phone": 1}


def test_pii_preserves_domain_ids_amounts_and_non_luhn_numbers():
    raw = (
        "Cuenta ACC-1001, operación TXN-9002 por 1299.00 EUR (64,90 €), "
        "pedido #NH-44821, cláusula NP-FRD-2.1, ref no-luhn 1111 1111 1111 1111."
    )
    res = redact_pii(raw)

    assert res.had_pii is False
    assert res.redacted_text == raw


def test_redact_value_recursively_scrubs_nested_dicts():
    payload = {
        "account_id": "ACC-1001",
        "ticket_text": "Mi correo es test@novapay.eu y tarjeta 4532-0151-1283-0366",
        "nested": [{"note": "IBAN ES91 2100 0418 4502 0005 1332"}],
    }
    clean = redact_value(payload)
    assert clean["account_id"] == "ACC-1001"
    assert "[REDACTED_EMAIL]" in clean["ticket_text"]
    assert "[REDACTED_CARD_****0366]" in clean["ticket_text"]
    assert clean["nested"][0]["note"] == "IBAN [REDACTED_IBAN]"


class _Transient503(Exception):
    status_code = 503


class _Client400(Exception):
    status_code = 400


class _DummySchema(BaseModel):
    ok: bool


def _make_stub_ai_client(sleep_calls: list[float]) -> AIClient:
    client = AIClient.__new__(AIClient)
    client.settings = SimpleNamespace(llm_model="gemini-3.8-flash", langfuse_enabled=False)
    client.max_retries = 2
    client.retry_base_delay = 0.5
    client._sleep = sleep_calls.append
    client._langfuse = None
    client._prompt_cache = {}
    return client


def test_ai_client_retries_transient_503_with_backoff_and_succeeds():
    sleeps: list[float] = []
    client = _make_stub_ai_client(sleeps)

    attempts = {"n": 0}

    def flaky_call():
        attempts["n"] += 1
        if attempts["n"] == 1:
            raise _Transient503("503 Service Unavailable")
        return "SUCCESS"

    assert client._call_with_retry(flaky_call, operation="test_op") == "SUCCESS"
    assert attempts["n"] == 2
    assert len(sleeps) == 1
    assert sleeps[0] >= 0.5


def test_ai_client_fails_fast_on_400_without_retrying():
    sleeps: list[float] = []
    client = _make_stub_ai_client(sleeps)

    attempts = {"n": 0}

    def bad_request():
        attempts["n"] += 1
        raise _Client400("400 Invalid Argument")

    with pytest.raises(_Client400):
        client._call_with_retry(bad_request, operation="test_op")
    assert attempts["n"] == 1
    assert sleeps == []


def test_ai_client_raises_unavailable_after_exhausting_retries():
    sleeps: list[float] = []
    client = _make_stub_ai_client(sleeps)

    def always_503():
        raise _Transient503("503 Service Unavailable")

    with pytest.raises(AIClientUnavailableError):
        client._call_with_retry(always_503, operation="test_op")
    assert len(sleeps) == 2


def test_ai_client_run_structured_scrubs_pii_before_vertex_call():
    sleeps: list[float] = []
    client = _make_stub_ai_client(sleeps)
    client.prompts_dir = __import__("pathlib").Path("prompts")

    sent_prompts: list[str] = []

    class _FakeModels:
        def generate_content(self, *, model, contents, config):
            sent_prompts.append(contents)
            return SimpleNamespace(text='{"ok": true}', candidates=[], usage_metadata=None)

    client._genai = SimpleNamespace(models=_FakeModels())

    out = client.run_structured(
        prompt_name="extract_v1",
        variables={
            "conversation_history": "Sin historial",
            "ticket_text": "Cargo en mi tarjeta 4532 0151 1283 0366, DNI 12345678Z",
        },
        response_schema=_DummySchema,
    )
    assert out.ok is True
    assert len(sent_prompts) == 1
    assert "4532 0151 1283" not in sent_prompts[0]
    assert "12345678Z" not in sent_prompts[0]
    assert "[REDACTED_CARD_****0366]" in sent_prompts[0]
    assert "[REDACTED_DNI_NIE]" in sent_prompts[0]


def test_nodes_fail_safe_to_human_escalation_when_llm_unavailable():
    class _DownAIClient:
        def run_structured(self, **kwargs):
            raise AIClientUnavailableError("Vertex AI 503 after 3 attempts")

        def run_with_tools(self, **kwargs):
            raise AIClientUnavailableError("Vertex AI 503 after 3 attempts")

    down = _DownAIClient()

    # 1. guardrail_and_extract degrades to ESCALATE_HUMAN
    ext_out = guardrail_and_extract(
        {"ticket_text": "Me han cobrado dos veces en Zara", "account_id": "ACC-1001"},
        ai_client=down,
    )
    assert ext_out["force_decision"] == "ESCALATE_HUMAN"
    assert "LLM_UNAVAILABLE_FALLBACK" in ext_out["risk_flags"]

    # 2. resolve_ticket degrades to ESCALATE_HUMAN
    res_out = resolve_ticket(
        {
            "thread_id": "ticket-fallback",
            "account_id": "ACC-1001",
            "ticket_text": "Me han cobrado dos veces en Zara",
            "db_context": {"transaction_id": "TXN-9002", "account_id": "ACC-1001", "amount_eur": 64.9},
            "retrieved_chunks": [],
            "risk_flags": [],
        },
        ai_client=down,
    )
    assert res_out["final_decision"].decision == "ESCALATE_HUMAN"
    assert "LLM_UNAVAILABLE_FALLBACK" in res_out["final_decision"].risk_flags
    assert res_out["pending_action"] is None


def test_review_endpoint_rejects_thread_paused_at_confirm_action_with_409():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.api.routes import router

    class _PausedAtConfirmGraph:
        def get_state(self, config):
            return SimpleNamespace(values={"final_decision": object()}, next=("confirm_action",))

    app = FastAPI()
    app.include_router(router)
    app.state.graph = _PausedAtConfirmGraph()
    app.state.ai_client = SimpleNamespace()
    client = TestClient(app)

    resp = client.post(
        "/disputes/ticket-confirm-1/review",
        json={"action": "APPROVE", "analyst_notes": "Intentando aprobar en pausa incorrecta"},
    )
    assert resp.status_code == 409
    assert "confirm_action" in resp.json()["detail"]


def test_followup_attachment_and_rag_outages_degrade_safely(monkeypatch):
    import base64

    from app.agent import nodes as agent_nodes
    from app.agent.schemas import TicketExtraction, TriageDecision
    from app.api.routes import _analyze_attachment
    from app.api.schemas import EvidenceAttachment, TriageRequest

    class _DownAIClient:
        def run_structured(self, **kwargs):
            raise AIClientUnavailableError("503 down")

        def run_multimodal_structured(self, **kwargs):
            raise AIClientUnavailableError("503 down")

    down = _DownAIClient()

    # 1. Attachment outage returns evidence_unavailable and guardrail escalates safely
    req = TriageRequest(
        account_id="ACC-1005",
        ticket_text="Adjunto prueba de contacto con el comercio NordicHome Decor.",
        attachment=EvidenceAttachment(
            filename="mail.png",
            mime_type="image/png",
            data_base64=base64.b64encode(b"\x89PNG\r\n\x1a\nfakedata").decode(),
        ),
    )
    ev = _analyze_attachment(req, down)
    assert ev is not None and ev.get("evidence_unavailable") is True
    ext_out = guardrail_and_extract(
        {"ticket_text": req.ticket_text, "account_id": "ACC-1005", "evidence_analysis": ev},
        ai_client=down,
    )
    assert ext_out["force_decision"] == "ESCALATE_HUMAN"
    assert "EVIDENCE_LLM_UNAVAILABLE" in ext_out["risk_flags"]

    # 2. RAG outage in gather_context -> risk_check preserves ESCALATE_HUMAN
    monkeypatch.setattr(agent_nodes, "find_transaction_context", lambda **kw: {"transaction_id": "TXN-9002", "amount_eur": 64.9})
    monkeypatch.setattr(agent_nodes, "retrieve_policies", lambda **kw: (_ for _ in ()).throw(AIClientUnavailableError("embed 503")))
    monkeypatch.setattr(agent_nodes, "retrieve_customer_memories", lambda **kw: [])
    gathered = agent_nodes.gather_context(
        {
            "account_id": "ACC-1001",
            "ticket_text": "Cargo duplicado en Zara",
            "extraction": TicketExtraction(
                intent="new_dispute",
                dispute_category="duplicate",
                search_query="cargo duplicado",
                prompt_injection_detected=False,
            ),
        }
    )
    assert gathered["force_decision"] == "ESCALATE_HUMAN"
    assert "RAG_UNAVAILABLE_FALLBACK" in gathered["risk_flags"]
    checked = agent_nodes.risk_check(gathered)
    assert checked["force_decision"] == "ESCALATE_HUMAN"

    # 3. Follow-up outage returns graceful status reply
    prior = TriageDecision(
        decision="AUTO_APPROVE",
        decided_by="llm_policy",
        transaction_id="TXN-9002",
        citations=["NP-DUP-2.1"],
        risk_flags=[],
        internal_reasoning="OK",
        customer_response="Aprobado.",
    )
    fu = agent_nodes.answer_followup(
        {"ticket_text": "¿Cuándo llega el dinero?", "final_decision": prior, "messages": []},
        ai_client=down,
    )
    assert "aprobado" in fu["final_decision"].customer_response
    assert "AUTO_APPROVE" not in fu["final_decision"].customer_response


def test_memory_and_rag_embeddings_redact_pii_and_respect_eval_disable(monkeypatch):
    from app.memory import store as mem_store
    from app.rag import retriever as rag_retriever

    captured: list[str] = []

    class _FakeGenAIClient:
        def __init__(self, **kwargs):
            self.models = self

        def embed_content(self, *, model, contents, config):
            captured.append(contents.parts[0].text)
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1] * 4)])

    monkeypatch.setattr(mem_store.genai, "Client", _FakeGenAIClient)
    monkeypatch.setattr(rag_retriever.genai, "Client", _FakeGenAIClient)
    fake_settings = SimpleNamespace(
        gcp_project_id="p",
        gcp_location="eu",
        embedding_model="gemini-embedding-2",
        embedding_dimensions=4,
    )

    mem_store._embed_memory_text("Tarjeta 4532 0151 1283 0366", "RETRIEVAL_QUERY", fake_settings)
    rag_retriever.embed_query("IBAN ES91 2100 0418 4502 0005 1332", fake_settings, sleep_fn=lambda _: None)

    assert len(captured) == 2
    assert "4532 0151 1283" not in captured[0]
    assert "[REDACTED_CARD_****0366]" in captured[0]
    assert "2100 0418 4502" not in captured[1]
    assert "[REDACTED_IBAN]" in captured[1]

    # NOVAPAY_EVAL_MODE=1 disables memory reads/writes AND dispute_actions writes
    monkeypatch.setenv("NOVAPAY_EVAL_MODE", "1")
    from app.agent.schemas import TriageDecision
    from app.agent.tools import _record_action

    dummy_decision = TriageDecision(
        decision="AUTO_APPROVE",
        decided_by="llm_policy",
        transaction_id="TXN-9002",
        citations=["NP-DUP-2.1"],
        risk_flags=[],
        internal_reasoning="ok",
        customer_response="ok",
    )
    assert mem_store.save_customer_memory("ACC-1001", "eval-123", dummy_decision) is False
    assert mem_store.retrieve_customer_memories("ACC-1001", "zara") == []
    assert _record_action("ACC-1001", "eval-123", "TXN-9002", "ISSUE_PROVISIONAL_CREDIT", "eval") is False


def test_invalid_evidence_is_purged_in_graph_while_valid_evidence_persists_across_turns():
    from contextlib import nullcontext

    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from app.agent.schemas import TriageDecision
    from app.api.routes import router

    # 1. Poisoned or unavailable attachments are purged immediately inside guardrail_and_extract
    out_unavail = guardrail_and_extract(
        {
            "ticket_text": "Adjunto captura",
            "account_id": "ACC-1005",
            "evidence_analysis": {"evidence_unavailable": True, "red_flags": ["EVIDENCE_LLM_UNAVAILABLE"]},
        },
        ai_client=SimpleNamespace(),
    )
    assert out_unavail["evidence_analysis"] is None
    assert out_unavail["force_decision"] == "ESCALATE_HUMAN"

    out_inj = guardrail_and_extract(
        {
            "ticket_text": "Adjunto factura",
            "account_id": "ACC-1005",
            "evidence_analysis": {"prompt_injection_detected": True},
        },
        ai_client=SimpleNamespace(),
    )
    assert out_inj["evidence_analysis"] is None
    assert out_inj["force_decision"] == "ESCALATE_HUMAN"

    # 2. A follow-up turn without a new file omits `evidence_analysis` so valid prior evidence is preserved
    received_inputs: list[dict] = []

    class _CaptureGraph:
        def get_state(self, config):
            return SimpleNamespace(values={}, next=())

        def invoke(self, inp, config):
            received_inputs.append(inp)
            return {
                "final_decision": TriageDecision(
                    decision="AUTO_APPROVE",
                    decided_by="llm_policy",
                    transaction_id="TXN-9002",
                    citations=["NP-DUP-2.1"],
                    risk_flags=[],
                    internal_reasoning="ok",
                    customer_response="Aprobado.",
                ),
            }

    app = FastAPI()
    app.include_router(router)
    app.state.graph = _CaptureGraph()
    app.state.ai_client = SimpleNamespace(start_trace=lambda **kw: nullcontext(None))
    client = TestClient(app)

    resp = client.post(
        "/disputes/triage",
        json={
            "account_id": "ACC-1001",
            "thread_id": "ticket-existing",
            "ticket_text": "Es el pedido de 115 EUR de hace un mes.",
        },
        headers={"X-Forwarded-For": "127.0.0.1"},
    )
    assert resp.status_code == 200
    assert "evidence_analysis" not in received_inputs[0]


def test_per_prompt_http_timeout_and_httpx_timeout_retry():
    import httpx

    sleeps: list[float] = []
    client = _make_stub_ai_client(sleeps)
    client.prompts_dir = __import__("pathlib").Path("prompts")

    captured_timeouts: list[int | None] = []
    attempts = {"n": 0}

    class _FlakyTimeoutModels:
        def generate_content(self, *, model, contents, config):
            captured_timeouts.append(config.http_options.timeout if config.http_options else None)
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise httpx.ReadTimeout("Vertex AI timed out")
            return SimpleNamespace(text='{"ok": true}', candidates=[], usage_metadata=None)

    client._genai = SimpleNamespace(models=_FlakyTimeoutModels())

    out = client.run_structured(
        prompt_name="extract_v1",
        variables={"conversation_history": "Sin historial", "ticket_text": "Cargo duplicado"},
        response_schema=_DummySchema,
    )
    assert out.ok is True
    assert attempts["n"] == 2
    assert len(sleeps) == 1
    assert captured_timeouts == [15000, 15000]
    assert client.load_prompt("resolve_v1").timeout_seconds == 45.0
    assert client.load_prompt("evidence_v1").timeout_seconds == 30.0
