"""PostgreSQL read repository for accounts and transactions.

Supports:
1. Direct lookup by `transaction_id` (with optional anti-IDOR `account_id` ownership check).
2. Natural-language lookup by `account_id` + extracted `merchant_hint` / `amount_hint`
   so logged-in customers never need to know or type internal `TXN-XXXX` IDs.
"""

from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import psycopg
from psycopg.rows import dict_row

from app.core.config import Settings, get_settings

BASE_SELECT = """
SELECT
    t.transaction_id,
    t.account_id,
    t.merchant_name,
    t.merchant_category,
    t.amount_eur,
    t.currency,
    t.status,
    t.card_present,
    t.three_ds_authenticated,
    t.occurred_at,
    a.customer_name,
    a.tier,
    a.account_created_at,
    a.risk_score,
    a.disputes_last_90d,
    a.kyc_verified
FROM transactions t
JOIN accounts a ON a.account_id = t.account_id
"""

DUPLICATE_CANDIDATES_SQL = """
SELECT
    transaction_id,
    merchant_name,
    amount_eur,
    status,
    occurred_at
FROM transactions
WHERE account_id = %s
  AND merchant_name = %s
  AND amount_eur = %s
  AND transaction_id <> %s
  AND ABS(EXTRACT(EPOCH FROM (occurred_at - %s))) <= 86400
ORDER BY occurred_at ASC;
"""


def _format_context(row: dict[str, Any], duplicates: list[dict[str, Any]]) -> dict[str, Any]:
    now_utc = datetime.now(UTC)
    occurred_at: datetime = row["occurred_at"]
    account_created_at: datetime = row["account_created_at"]

    return {
        "transaction_id": row["transaction_id"],
        "account_id": row["account_id"],
        "customer_name": row["customer_name"],
        "tier": row["tier"],
        "account_age_days": (now_utc - account_created_at).days,
        "risk_score": int(row["risk_score"]),
        "disputes_last_90d": int(row["disputes_last_90d"]),
        "kyc_verified": bool(row["kyc_verified"]),
        "merchant_name": row["merchant_name"],
        "merchant_category": row["merchant_category"],
        "amount_eur": float(row["amount_eur"]),
        "currency": row["currency"],
        "status": row["status"],
        "card_present": bool(row["card_present"]),
        "three_ds_authenticated": bool(row["three_ds_authenticated"]),
        "occurred_at": occurred_at.isoformat(),
        "days_since_transaction": (now_utc - occurred_at).days,
        "same_day_duplicate_transactions": [
            {
                "transaction_id": d["transaction_id"],
                "amount_eur": float(d["amount_eur"]),
                "status": d["status"],
                "occurred_at": d["occurred_at"].isoformat(),
            }
            for d in duplicates
        ],
    }


def _find_by_hints(
    cur: psycopg.Cursor[dict[str, Any]],
    account_id: str | None,
    merchant_hint: str | None,
    amount_hint: float | None,
) -> dict[str, Any] | None:
    """Resolve a transaction using natural hints (merchant / amount), scoped to account_id when provided."""
    if not merchant_hint and amount_hint is None:
        return None

    conditions: list[str] = []
    params: list[Any] = []

    if account_id:
        conditions.append("t.account_id = %s")
        params.append(account_id.strip().upper())

    if merchant_hint:
        # Match against the first meaningful token (e.g. "Zara" matches "Zara Online ES")
        token = merchant_hint.strip().split()[0]
        conditions.append("t.merchant_name ILIKE %s")
        params.append(f"%{token}%")

    if amount_hint is not None:
        conditions.append("ABS(t.amount_eur - %s) <= 0.05")
        params.append(amount_hint)

    sql = f"{BASE_SELECT} WHERE {' AND '.join(conditions)} ORDER BY t.occurred_at DESC LIMIT 1;"
    cur.execute(sql, tuple(params))
    row = cur.fetchone()
    if row is not None:
        return row

    # Fallback: if both merchant and amount were provided and strict AND missed,
    # try matching by merchant only (scoped to account_id if present)
    if merchant_hint and amount_hint is not None:
        fb_conditions: list[str] = []
        fb_params: list[Any] = []
        if account_id:
            fb_conditions.append("t.account_id = %s")
            fb_params.append(account_id.strip().upper())
        token = merchant_hint.strip().split()[0]
        fb_conditions.append("t.merchant_name ILIKE %s")
        fb_params.append(f"%{token}%")
        fb_sql = f"{BASE_SELECT} WHERE {' AND '.join(fb_conditions)} ORDER BY t.occurred_at DESC LIMIT 1;"
        cur.execute(fb_sql, tuple(fb_params))
        return cur.fetchone()

    return None


def find_transaction_context(
    transaction_id: str | None = None,
    account_id: str | None = None,
    merchant_hint: str | None = None,
    amount_hint: float | None = None,
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    """Locate a transaction by ID or natural hints (merchant/amount) and enrich with account & duplicates."""
    cfg = settings or get_settings()
    with psycopg.connect(cfg.database_url, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            row: dict[str, Any] | None = None
            if transaction_id:
                if account_id:
                    # Anti-IDOR: ensure the requested transaction belongs to the logged-in account
                    cur.execute(
                        f"{BASE_SELECT} WHERE t.transaction_id = %s AND t.account_id = %s;",
                        (transaction_id.strip().upper(), account_id.strip().upper()),
                    )
                else:
                    cur.execute(
                        f"{BASE_SELECT} WHERE t.transaction_id = %s;",
                        (transaction_id.strip().upper(),),
                    )
                row = cur.fetchone()
            else:
                row = _find_by_hints(
                    cur,
                    account_id=account_id,
                    merchant_hint=merchant_hint,
                    amount_hint=amount_hint,
                )

            if row is None:
                return None

            cur.execute(
                DUPLICATE_CANDIDATES_SQL,
                (
                    row["account_id"],
                    row["merchant_name"],
                    row["amount_eur"],
                    row["transaction_id"],
                    row["occurred_at"],
                ),
            )
            duplicates = cur.fetchall()

    return _format_context(row, duplicates)


# Backwards-compatible alias
def get_transaction_context(
    transaction_id: str,
    settings: Settings | None = None,
) -> dict[str, Any] | None:
    return find_transaction_context(transaction_id=transaction_id, settings=settings)


def list_demo_accounts(settings: Settings | None = None) -> list[dict[str, Any]]:
    """Return all demo accounts with their transactions for the interactive NovaPay UI."""
    cfg = settings or get_settings()
    now_utc = datetime.now(UTC)

    with psycopg.connect(cfg.database_url, row_factory=dict_row) as conn:
        with conn.cursor() as cur:
            cur.execute(
                """
                SELECT account_id, customer_name, tier, account_created_at,
                       risk_score, disputes_last_90d, kyc_verified
                FROM accounts
                ORDER BY account_id ASC;
                """
            )
            account_rows = cur.fetchall()

            cur.execute(
                """
                SELECT transaction_id, account_id, merchant_name, merchant_category,
                       amount_eur, currency, status, card_present,
                       three_ds_authenticated, occurred_at
                FROM transactions
                ORDER BY occurred_at DESC;
                """
            )
            tx_rows = cur.fetchall()

    tx_by_account: dict[str, list[dict[str, Any]]] = {}
    for t in tx_rows:
        occ: datetime = t["occurred_at"]
        tx_by_account.setdefault(t["account_id"], []).append(
            {
                "transaction_id": t["transaction_id"],
                "merchant_name": t["merchant_name"],
                "merchant_category": t["merchant_category"],
                "amount_eur": float(t["amount_eur"]),
                "currency": t["currency"],
                "status": t["status"],
                "card_present": bool(t["card_present"]),
                "three_ds_authenticated": bool(t["three_ds_authenticated"]),
                "occurred_at": occ.isoformat(),
                "days_since_transaction": (now_utc - occ).days,
            }
        )

    return [
        {
            "account_id": a["account_id"],
            "customer_name": a["customer_name"],
            "tier": a["tier"],
            "account_age_days": (now_utc - a["account_created_at"]).days,
            "risk_score": int(a["risk_score"]),
            "disputes_last_90d": int(a["disputes_last_90d"]),
            "kyc_verified": bool(a["kyc_verified"]),
            "transactions": tx_by_account.get(a["account_id"], []),
        }
        for a in account_rows
    ]
