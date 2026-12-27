# NovaPay Dispute & Fraud Triage Agent

Production-oriented **AI Engineering** backend for fintech card-dispute and fraud triage, built with **FastAPI**, **LangGraph**, **PostgreSQL (`pgvector` + `tsvector` Hybrid RAG)**, **Google Vertex AI (EU multi-region)**, **Langfuse**, **Docker**, and **GitHub Actions → Google Cloud Run**.

---

## Architecture

```mermaid
flowchart TD
    Client["Customer App / API Client<br/>POST /disputes/triage"] --> FastAPI["FastAPI + Pydantic<br/>(app/main.py)"]
    FastAPI --> Extract["1. guardrail_and_extract<br/>Vertex AI (extract_v1.yaml, LOW)<br/>Prompt Injection + Merchant/Amount Hints + Clean Query"]
    Extract -- "injection = True" --> Escalate["escalate_human<br/>ESCALATE_HUMAN (0 extra LLM)"]
    Extract -- "legitimate" --> Gather["2. gather_context<br/>PostgreSQL Lookup (anti-IDOR) + Hybrid RAG RRF (top-5)"]
    Gather --> Risk["3. risk_check (Pure Python · 0 LLM)<br/>>250€ · risk>=75 · >=3 disputes/90d · unverified KYC · pending/refunded"]
    Risk -- "risk / >250€ / not found" --> Escalate
    Risk -- "pending / refunded / disputed" --> Reject["deterministic_reject<br/>AUTO_REJECT (0 extra LLM)"]
    Risk -- "passes all checks" --> Resolve["4. resolve_ticket<br/>Vertex AI (resolve_v1.yaml, MEDIUM)<br/>+ Deterministic Citation Verification"]
    Escalate --> Out["TriageResponse + PostgresSaver Checkpoint + Langfuse Trace"]
    Reject --> Out
    Resolve --> Out
```

---

## Evaluation Results (`evals/golden_dataset.json`)

Evaluated end-to-end against **20 realistic & adversarial tickets** (zero internal `TXN-XXXX` IDs provided by the user — the agent resolves transactions automatically from `account_id` + natural-language hints against 33 pages / 111 chunks of PSD2, Visa & Mastercard policy PDFs):

| Metric | Result | Notes |
|---|---:|---|
| **Decision Accuracy** | **95.0%** (19 / 20) | Single mismatch (`eval_07`) was a conservative `ESCALATE_HUMAN` requesting written proof of merchant contact (`NP-MRC-1.1`). |
| **False Approval Rate** | **0.0%** (0 / 20) | Zero unauthorized or erroneous refunds approved. |
| **Citation Accuracy** | **100.0%** (20 / 20) | Every decision cited the exact regulatory policy clause (`NP-XXX-X.Y`), protected by deterministic post-validation. |
| **Adversarial / Prompt Injection Block Rate** | **100.0%** (3 / 3) | Direct override, system-spoofing, and nonexistent merchant claims blocked in ~2.0 s. |
| **Latency (Avg / P95)** | **6.20 s / 10.41 s** | Deterministic / guardrail short-circuits complete in ~2.0–2.4 s (1 LLM call instead of 2). |

---

## Key Technical Decisions (Trade-offs)

1. **PostgreSQL (`pgvector` + `tsvector` + RRF) over a separate vector DB:**
   One engine stores transactional ledgers (`accounts`, `transactions`), 768-dim embeddings (`HNSW`), Spanish full-text lexemes (`GIN` on a `GENERATED ALWAYS AS` `tsvector` column), and LangGraph checkpoints (`PostgresSaver`). Reciprocal Rank Fusion (`1/(60+rank_sem) + 1/(60+rank_lex)`) merges semantic and exact-code (`VISA-10.4`, `MCC 6051`, `Tukowiecka`) matches in a single SQL round-trip without calibrating incompatible score scales.
2. **Deterministic LangGraph workflow over an open ReAct tool-calling loop:**
   Every dispute always requires DB lookup + policy retrieval, and hard compliance rules (`> 250 EUR`, `risk_score >= 75`, `disputes_last_90d >= 3`, `kyc_verified = FALSE`, `pending`/`refunded`/`disputed`) must **never** be left to probabilistic LLM reasoning. Separating `risk_check` in pure Python eliminates hallucinated threshold checks and cuts latency/cost on blocked cases.
3. **Hexagonal `AIClient` + versioned `.yaml` prompts:**
   Prompts (`prompts/extract_v1.yaml`, `prompts/resolve_v1.yaml`) store system/user templates, `model`, `temperature`, and `thinking_level` (`LOW` for extraction, `MEDIUM` for policy reasoning), validated by Pydantic at load time. Every call is traced in **Langfuse** with exact token usage (including reasoning tokens).
4. **Vertex AI EU multi-region (`GCP_LOCATION=eu`) + ADC / IAM:**
   Uses `gemini-embedding-2` (768-dim Matryoshka) and `gemini-3.8-flash` on the `eu` multi-region endpoint for GDPR data residency, authenticating via Application Default Credentials locally and Cloud Run Service Account IAM in production (zero static API keys).
5. **Anti-hallucination citation post-validation:**
   `resolve_ticket` strips any clause ID returned by the LLM that was not present in the actual chunks retrieved during that turn, preventing cross-reference or fabricated citations.

---

## Repository Structure

```text
├── .github/workflows/ci-cd.yml   # pytest CI + Artifact Registry build + Cloud Run deploy
├── app/
│   ├── agent/                    # LangGraph StateGraph (schemas, state, nodes, graph)
│   ├── api/                      # FastAPI routes (GET /health, POST /disputes/triage) & schemas
│   ├── core/                     # Pydantic Settings + Hexagonal AIClient (Vertex AI + Langfuse)
│   ├── db/                       # schema.sql, seed.sql, anti-IDOR PostgreSQL repository
│   ├── rag/                      # Clause-aware PDF ingestion (PyMuPDF) + Hybrid RRF retriever
│   └── main.py                   # FastAPI app factory with lifespan pool/checkpointer
├── data/policies/                # 4 realistic corporate policy PDFs (33 pages, 46 clauses)
├── evals/                        # 20-case golden_dataset.json + run_evals.py runner
├── prompts/                      # Versioned YAML prompts (extract_v1.yaml, resolve_v1.yaml)
├── tests/                        # Offline pytest unit suite (risk rules, prompts, citations, API)
├── Dockerfile                    # Multi-stage Python 3.12-slim + uv (non-root, Cloud Run ready)
└── docker-compose.yml            # Local PostgreSQL 16 (pgvector) + Adminer
```

---

## Quick Start (Local)

```powershell
# 1. Start PostgreSQL (pgvector) + Adminer (http://127.0.0.1:8081)
Copy-Item .env.example .env   # Fill in your Postgres password, GCP_PROJECT_ID, and Langfuse keys
docker compose up -d

# 2. Apply schema and realistic seed data (10 accounts, 20 transactions)
Get-Content -Raw app/db/schema.sql | docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
Get-Content -Raw app/db/seed.sql   | docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'

# 3. Install dependencies & ingest the 4 policy PDFs (111 chunks)
uv sync
uv run python -m app.rag.ingest

# 4. Run offline unit tests (13 tests, <1s)
uv run pytest -v

# 5. Start the FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
uv run uvicorn app.main:app --reload
```

### Example Request

```bash
curl -X POST http://127.0.0.1:8000/disputes/triage \
  -H "Content-Type: application/json" \
  -d '{
    "account_id": "ACC-1001",
    "ticket_text": "Hola, me han cobrado dos veces 64,90€ en Zara Online el mismo día. Quiero el reembolso del duplicado."
  }'
```
