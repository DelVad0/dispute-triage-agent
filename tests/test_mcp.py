"""Offline unit tests for the NovaPay MCP Server (Tools, Resources, Prompts)."""

from __future__ import annotations

import asyncio
import json

from app.mcp import server as mcp_server
from app.rag.retriever import RetrievedChunk


def test_mcp_server_registers_all_tools_resources_and_prompts():
    tools = asyncio.run(mcp_server.mcp.list_tools())
    resources = asyncio.run(mcp_server.mcp.list_resources())
    templates = asyncio.run(mcp_server.mcp.list_resource_templates())
    prompts = asyncio.run(mcp_server.mcp.list_prompts())

    tool_names = {t.name for t in tools}
    assert tool_names == {
        "search_novapay_policies",
        "lookup_customer_transaction",
        "get_fraud_telemetry",
        "get_customer_memories",
        "triage_dispute",
        "review_dispute",
    }

    resource_uris = {str(r.uri) for r in resources}
    assert "novapay://accounts" in resource_uris

    template_uris = {str(t.uri_template) for t in templates}
    assert "novapay://disputes/{thread_id}" in template_uris

    prompt_names = {p.name for p in prompts}
    assert "investigate_dispute" in prompt_names


def test_mcp_get_fraud_telemetry_tool_returns_hk_anomaly():
    result = mcp_server.get_fraud_telemetry("TXN-9003")
    assert result["transaction_id"] == "TXN-9003"
    assert result["ip_country"] == "HK"
    assert result["device_recognized"] is False


def test_mcp_search_novapay_policies_formats_chunks_and_clamps_top_k(monkeypatch):
    captured: dict = {}

    def fake_retrieve(query: str, top_k: int = 5, category=None):
        captured["query"] = query
        captured["top_k"] = top_k
        captured["category"] = category
        return [
            RetrievedChunk(
                id=1,
                doc_name="novapay_unauthorized_fraud_policy_v2.pdf",
                clause_id="NP-FRD-2.1",
                section_title="Fraude online sin 3D Secure",
                category="fraud",
                page_number=3,
                content="Las operaciones CNP sin 3DS <= 250 EUR se aprueban directamente.",
                semantic_rank=1,
                lexical_rank=1,
                rrf_score=0.0328,
            )
        ]

    monkeypatch.setattr(mcp_server, "retrieve_policies", fake_retrieve)

    out = mcp_server.search_novapay_policies("fraude sin 3DS", top_k=99, category="fraud")
    assert captured["top_k"] == 10  # clamped to max 10
    assert captured["category"] == "fraud"
    assert len(out) == 1
    assert out[0]["clause_id"] == "NP-FRD-2.1"
    assert out[0]["rrf_score"] == 0.0328


def test_mcp_lookup_customer_transaction_not_found_and_found(monkeypatch):
    monkeypatch.setattr(mcp_server, "find_transaction_context", lambda **kwargs: None)
    missing = mcp_server.lookup_customer_transaction(account_id="acc-1001", merchant_hint="FakeShop")
    assert missing["found"] is False
    assert missing["account_id"] == "ACC-1001"

    monkeypatch.setattr(
        mcp_server,
        "find_transaction_context",
        lambda **kwargs: {"transaction_id": "TXN-9002", "merchant_name": "Zara Online ES", "amount_eur": 64.9},
    )
    found = mcp_server.lookup_customer_transaction(account_id="ACC-1001", merchant_hint="Zara")
    assert found["found"] is True
    assert found["transaction_id"] == "TXN-9002"


def test_mcp_accounts_resource_and_investigate_prompt(monkeypatch):
    monkeypatch.setattr(
        mcp_server,
        "list_demo_accounts",
        lambda: [{"account_id": "ACC-1001", "customer_name": "Lucía Fernández", "risk_score": 12}],
    )
    raw = mcp_server.read_accounts_resource()
    parsed = json.loads(raw)
    assert parsed["accounts"][0]["account_id"] == "ACC-1001"

    prompt_text = mcp_server.investigate_dispute(account_id="ACC-1002", merchant="TechGadgets HK")
    assert "ACC-1002" in prompt_text
    assert "TechGadgets HK" in prompt_text
    assert "250 EUR" in prompt_text
