-- =============================================================================
-- NovaPay Dispute & Fraud Triage Agent - Database Schema
-- PostgreSQL 16 + pgvector
-- =============================================================================

CREATE EXTENSION IF NOT EXISTS vector;

-- -----------------------------------------------------------------------------
-- 1. Accounts (core banking / risk profile)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS accounts (
    account_id         TEXT PRIMARY KEY,
    customer_name      TEXT NOT NULL,
    tier               TEXT NOT NULL CHECK (tier IN ('standard', 'premium', 'business')),
    account_created_at TIMESTAMPTZ NOT NULL,
    risk_score         INTEGER NOT NULL CHECK (risk_score BETWEEN 0 AND 100),
    disputes_last_90d  INTEGER NOT NULL DEFAULT 0 CHECK (disputes_last_90d >= 0),
    kyc_verified       BOOLEAN NOT NULL DEFAULT TRUE
);

-- -----------------------------------------------------------------------------
-- 2. Transactions (card & payment ledger)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS transactions (
    transaction_id         TEXT PRIMARY KEY,
    account_id             TEXT NOT NULL REFERENCES accounts(account_id),
    merchant_name          TEXT NOT NULL,
    merchant_category      TEXT NOT NULL,
    amount_eur             NUMERIC(10, 2) NOT NULL CHECK (amount_eur > 0),
    currency               TEXT NOT NULL DEFAULT 'EUR',
    status                 TEXT NOT NULL CHECK (status IN ('settled', 'pending', 'refunded', 'disputed', 'chargeback_lost')),
    card_present           BOOLEAN NOT NULL,
    three_ds_authenticated BOOLEAN NOT NULL,
    occurred_at            TIMESTAMPTZ NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_transactions_account_id
    ON transactions (account_id);

-- -----------------------------------------------------------------------------
-- 3. Policy Chunks (Hybrid RAG: pgvector semantic + tsvector lexical)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS policy_chunks (
    id            BIGSERIAL PRIMARY KEY,
    doc_name      TEXT NOT NULL,
    clause_id     TEXT NOT NULL,
    section_title TEXT NOT NULL,
    category      TEXT NOT NULL,
    page_number   INTEGER NOT NULL CHECK (page_number > 0),
    content       TEXT NOT NULL,
    embedding     vector(768),
    search_tsv    tsvector GENERATED ALWAYS AS (
        to_tsvector(
            'spanish',
            coalesce(clause_id, '') || ' ' || coalesce(section_title, '') || ' ' || content
        )
    ) STORED
);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_tsv
    ON policy_chunks USING gin (search_tsv);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_embedding
    ON policy_chunks USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_policy_chunks_category
    ON policy_chunks (category);

-- -----------------------------------------------------------------------------
-- 4. Customer Memories (Long-Term cross-thread episodic memory per account)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS customer_memories (
    id             BIGSERIAL PRIMARY KEY,
    account_id     TEXT NOT NULL REFERENCES accounts(account_id),
    thread_id      TEXT NOT NULL,
    transaction_id TEXT,
    decision       TEXT NOT NULL,
    decided_by     TEXT NOT NULL,
    summary        TEXT NOT NULL,
    analyst_notes  TEXT,
    embedding      vector(768),
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_customer_memories_account_created
    ON customer_memories (account_id, created_at DESC);

CREATE INDEX IF NOT EXISTS idx_customer_memories_embedding
    ON customer_memories USING hnsw (embedding vector_cosine_ops);

-- -----------------------------------------------------------------------------
-- 5. Dispute Actions (Auditable side-effects executed by agent tools & HITL)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS dispute_actions (
    id             BIGSERIAL PRIMARY KEY,
    account_id     TEXT NOT NULL REFERENCES accounts(account_id),
    thread_id      TEXT NOT NULL,
    transaction_id TEXT,
    action_type    TEXT NOT NULL CHECK (
        action_type IN ('ISSUE_PROVISIONAL_CREDIT', 'FREEZE_CARD', 'FREEZE_CARD_DECLINED')
    ),
    amount_eur     NUMERIC(10, 2),
    clause_id      TEXT,
    reason         TEXT NOT NULL,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_dispute_actions_account_created
    ON dispute_actions (account_id, created_at DESC);

-- -----------------------------------------------------------------------------
-- 6. Daily Usage Quota (Persistent per-IP & global daily limits across restarts)
--    Stores only SHA-256 hashed IP keys (GDPR-friendly, no raw IPs persisted)
-- -----------------------------------------------------------------------------
CREATE TABLE IF NOT EXISTS daily_usage_quota (
    usage_date    DATE NOT NULL,
    subject_key   TEXT NOT NULL,
    request_count INTEGER NOT NULL DEFAULT 0,
    PRIMARY KEY (usage_date, subject_key)
);
