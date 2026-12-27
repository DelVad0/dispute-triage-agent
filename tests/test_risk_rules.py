"""Unit tests for deterministic risk & business rules in `app.agent.nodes.risk_check`.

Zero external calls (no Postgres, no Vertex AI) -> safe and fast for CI/CD.
"""

from __future__ import annotations

from app.agent.nodes import risk_check


def _base_db_context(**overrides):
    ctx = {
        "transaction_id": "TXN-9001",
        "account_id": "ACC-1001",
        "customer_name": "Lucía Fernández",
        "tier": "standard",
        "account_age_days": 420,
        "risk_score": 15,
        "disputes_last_90d": 0,
        "kyc_verified": True,
        "merchant_name": "Zara Online ES",
        "merchant_category": "ecommerce",
        "amount_eur": 64.90,
        "currency": "EUR",
        "status": "settled",
        "card_present": False,
        "three_ds_authenticated": False,
        "days_since_transaction": 5,
    }
    ctx.update(overrides)
    return ctx


def test_clean_transaction_passes_deterministic_checks():
    res = risk_check({"db_context": _base_db_context()})
    assert res["force_decision"] is None
    assert res["risk_flags"] == []
    assert res["force_citations"] == []


def test_missing_transaction_forces_escalation():
    res = risk_check({"db_context": None})
    assert res["force_decision"] == "ESCALATE_HUMAN"
    assert "NP-RSK-2.1" in res["force_citations"]
    assert "TRANSACTION_NOT_FOUND" in res["risk_flags"]


def test_pending_transaction_forces_deterministic_reject():
    res = risk_check({"db_context": _base_db_context(status="pending")})
    assert res["force_decision"] == "AUTO_REJECT"
    assert res["force_citations"] == ["NP-DUP-1.2"]


def test_refunded_transaction_forces_deterministic_reject():
    res = risk_check({"db_context": _base_db_context(status="refunded")})
    assert res["force_decision"] == "AUTO_REJECT"
    assert res["force_citations"] == ["NP-RSK-3.1"]


def test_already_disputed_transaction_forces_deterministic_reject():
    for st in ("disputed", "chargeback_lost"):
        res = risk_check({"db_context": _base_db_context(status=st)})
        assert res["force_decision"] == "AUTO_REJECT"
        assert res["force_citations"] == ["NP-RSK-3.2"]


def test_amount_over_250_forces_escalation_even_for_business_tier():
    res = risk_check({"db_context": _base_db_context(amount_eur=250.01, tier="business")})
    assert res["force_decision"] == "ESCALATE_HUMAN"
    assert "NP-RSK-1.1" in res["force_citations"]


def test_amount_exactly_250_passes_threshold():
    res = risk_check({"db_context": _base_db_context(amount_eur=250.00)})
    assert res["force_decision"] is None


def test_multiple_risk_flags_are_accumulated_for_analyst():
    res = risk_check(
        {
            "db_context": _base_db_context(
                amount_eur=400.00,
                risk_score=82,
                disputes_last_90d=4,
                kyc_verified=False,
            )
        }
    )
    assert res["force_decision"] == "ESCALATE_HUMAN"
    assert set(res["force_citations"]) == {
        "NP-RSK-1.1",
        "NP-RSK-1.2",
        "NP-RSK-1.3",
        "NP-RSK-1.4",
    }
    assert len(res["risk_flags"]) == 4
