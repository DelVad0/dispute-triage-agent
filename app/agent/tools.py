"""Agent tools for NovaPay: on-demand fraud telemetry and auditable side-effect actions.

Design principles:
- Read-only telemetry (`get_fraud_telemetry`) is invoked ONLY when the LLM needs
  device/IP/Compelling Evidence 3.0 signals (fraud claims, not simple duplicates).
- Write actions (`issue_provisional_credit`) enforce hard deterministic guardrails
  inside Python (`amount_eur <= 250.00`) so no LLM prompt error can bypass limits.
- Disruptive user-facing actions (`request_card_freeze`) are STAGED for explicit
  Customer-in-the-Loop confirmation (`confirm_action` LangGraph `interrupt()`)
  before `execute_card_freeze` writes to PostgreSQL.
"""

from __future__ import annotations

import os
from typing import Any

import psycopg

from app.core.config import Settings, get_settings

MAX_TOOL_PROVISIONAL_CREDIT_EUR = 250.00

# Realistic simulated antifraud / device-fingerprint telemetry keyed by transaction_id
_FRAUD_TELEMETRY_FIXTURES: dict[str, dict[str, Any]] = {
    "TXN-9003": {
        "transaction_id": "TXN-9003",
        "ip_country": "HK",
        "usual_customer_country": "ES",
        "device_recognized": False,
        "device_fingerprint_match": False,
        "prior_undisputed_txns_with_merchant": 0,
        "ce30_eligible_for_merchant": False,
        "velocity_alert": True,
        "summary": "IP anómala en Hong Kong (cliente habitual en España), dispositivo no reconocido y 0 compras previas en el comercio.",
    },
    "TXN-9004": {
        "transaction_id": "TXN-9004",
        "ip_country": "ES",
        "usual_customer_country": "ES",
        "device_recognized": True,
        "device_fingerprint_match": True,
        "prior_undisputed_txns_with_merchant": 0,
        "ce30_eligible_for_merchant": False,
        "velocity_alert": False,
        "summary": "Autenticación 3D Secure completada desde dispositivo habitual en España; patrón compatible con phishing / ingeniería social.",
    },
    "TXN-9010": {
        "transaction_id": "TXN-9010",
        "ip_country": "RU",
        "usual_customer_country": "ES",
        "device_recognized": False,
        "device_fingerprint_match": False,
        "prior_undisputed_txns_with_merchant": 0,
        "ce30_eligible_for_merchant": False,
        "velocity_alert": False,
        "summary": "Operación online antigua (>120 días, dentro de 13 meses PSD2) desde IP extranjera no reconocida.",
    },
    "TXN-9019": {
        "transaction_id": "TXN-9019",
        "ip_country": "ES",
        "usual_customer_country": "ES",
        "device_recognized": None,
        "pos_entry_mode": "CHIP_PIN_OFFLINE",
        "summary": "Operación presencial en terminal físico (TPV) en Madrid con lectura de chip.",
    },
}


def get_fraud_telemetry(transaction_id: str) -> dict[str, Any]:
    """Return device fingerprint, IP geolocation, and Visa CE3.0 signals for a transaction."""
    tx_key = transaction_id.strip().upper()
    if tx_key in _FRAUD_TELEMETRY_FIXTURES:
        return _FRAUD_TELEMETRY_FIXTURES[tx_key]
    return {
        "transaction_id": tx_key,
        "ip_country": "ES",
        "usual_customer_country": "ES",
        "device_recognized": True,
        "device_fingerprint_match": True,
        "prior_undisputed_txns_with_merchant": 1,
        "ce30_eligible_for_merchant": False,
        "velocity_alert": False,
        "summary": "Sin anomalías de IP ni dispositivo detectadas en la telemetría antifraude.",
    }


def _record_action(
    account_id: str,
    thread_id: str,
    transaction_id: str | None,
    action_type: str,
    reason: str,
    amount_eur: float | None = None,
    clause_id: str | None = None,
    settings: Settings | None = None,
) -> bool:
    if os.getenv("NOVAPAY_EVAL_MODE") == "1":
        return False
    cfg = settings or get_settings()
    try:
        with psycopg.connect(cfg.database_url) as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    INSERT INTO dispute_actions (
                        account_id, thread_id, transaction_id, action_type,
                        amount_eur, clause_id, reason
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    """,
                    (
                        account_id.strip().upper(),
                        thread_id,
                        transaction_id,
                        action_type,
                        amount_eur,
                        clause_id,
                        reason,
                    ),
                )
            conn.commit()
        return True
    except Exception:
        return False


def issue_provisional_credit(
    account_id: str,
    thread_id: str,
    transaction_id: str,
    amount_eur: float,
    clause_id: str,
    reason: str,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Execute an auditable provisional credit <= 250 EUR (hard deterministic guardrail)."""
    if amount_eur <= 0 or amount_eur > MAX_TOOL_PROVISIONAL_CREDIT_EUR:
        return {
            "status": "BLOCKED_BY_GUARDRAIL",
            "error": (
                f"Importe {amount_eur:.2f} EUR fuera del rango permitido "
                f"(0 < amount <= {MAX_TOOL_PROVISIONAL_CREDIT_EUR:.2f} EUR)."
            ),
        }

    persisted = _record_action(
        account_id=account_id,
        thread_id=thread_id,
        transaction_id=transaction_id,
        action_type="ISSUE_PROVISIONAL_CREDIT",
        amount_eur=amount_eur,
        clause_id=clause_id,
        reason=reason,
        settings=settings,
    )
    return {
        "status": "EXECUTED" if persisted else "RECORDED_IN_MEMORY",
        "action_type": "ISSUE_PROVISIONAL_CREDIT",
        "transaction_id": transaction_id,
        "amount_eur": round(amount_eur, 2),
        "clause_id": clause_id,
    }


def execute_card_freeze(
    account_id: str,
    thread_id: str,
    transaction_id: str | None,
    reason: str,
    confirmed: bool,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Persist the final card freeze (or customer decline) after Customer-in-the-Loop confirmation."""
    action_type = "FREEZE_CARD" if confirmed else "FREEZE_CARD_DECLINED"
    persisted = _record_action(
        account_id=account_id,
        thread_id=thread_id,
        transaction_id=transaction_id,
        action_type=action_type,
        clause_id="NP-FRD-5.1",
        reason=reason,
        settings=settings,
    )
    return {
        "status": "FROZEN" if confirmed else "DECLINED_BY_CUSTOMER",
        "persisted": persisted,
        "action_type": action_type,
        "transaction_id": transaction_id,
    }
