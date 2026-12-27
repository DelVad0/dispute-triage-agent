"""Unit tests for YAML prompt validation and anti-hallucination citation filtering."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from app.agent.nodes import resolve_ticket
from app.agent.schemas import LLMResolution, TicketExtraction
from app.core.ai_client import PromptTemplate


def test_all_yaml_prompts_validate_against_schema():
    prompt_files = list(Path("prompts").glob("*.yaml"))
    assert len(prompt_files) >= 2
    for path in prompt_files:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        tpl = PromptTemplate.model_validate(raw)
        assert tpl.id
        assert tpl.version
        assert tpl.system.strip()
        assert tpl.user.strip()


def test_prompt_template_raises_on_missing_variable():
    raw = yaml.safe_load(Path("prompts/resolve_v1.yaml").read_text(encoding="utf-8"))
    tpl = PromptTemplate.model_validate(raw)
    with pytest.raises(ValueError, match="missing required variables"):
        tpl.render_user({"ticket_text": "solo falta db_context y policy_context"})


def test_resolve_ticket_strips_hallucinated_citations():
    """Verify deterministic post-validation removes clause IDs not in retrieved RAG chunks."""

    class FakeAIClient:
        def run_structured(self, **kwargs):
            return LLMResolution(
                decision="AUTO_APPROVE",
                citations=["NP-DUP-2.1", "NP-FAKE-9.9", "NP-FRD-4.1"],
                internal_reasoning="Duplicado confirmado.",
                customer_response="Aprobado.",
            )

    state = {
        "ticket_text": "Cargo duplicado TXN-9002",
        "extraction": TicketExtraction(
            transaction_id="TXN-9002",
            dispute_category="duplicate",
            search_query="cargo duplicado",
            prompt_injection_detected=False,
        ),
        "db_context": {"transaction_id": "TXN-9002", "amount_eur": 64.90},
        "retrieved_chunks": [
            {
                "clause_id": "NP-DUP-2.1",
                "citation": "NP-DUP-2.1 (novapay_duplicate_and_billing_errors_v2.pdf, pág. 2)",
                "content": "Cargo duplicado liquidado...",
            }
        ],
        "risk_flags": [],
    }

    result = resolve_ticket(state, ai_client=FakeAIClient())  # type: ignore[arg-type]
    decision = result["final_decision"]
    # Only NP-DUP-2.1 was actually retrieved; NP-FAKE-9.9 and NP-FRD-4.1 must be stripped!
    assert decision.citations == ["NP-DUP-2.1"]
    assert decision.decision == "AUTO_APPROVE"
    assert decision.decided_by == "llm_policy"
