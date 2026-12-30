# NovaPay Dispute & Fraud Triage Agent (v2)

Production-oriented **AI Engineering** backend for fintech card-dispute and fraud triage, built with **FastAPI**, **LangGraph (Dual HITL + Bounded Tool Calling)**, **PostgreSQL (`pgvector` + `tsvector` Hybrid RAG & Episodic Memory)**, **Google Vertex AI (EU multi-region)**, **Langfuse**, **Docker**, and **GitHub Actions → Google Cloud Run**.

https://github.com/user-attachments/assets/18e83b10-1b71-4295-af5b-6805e889c44d

---

## Architecture (v2 LangGraph StateGraph)

[![NovaPay Dispute & Fraud Triage Agent v2 Architecture](docs/architecture.png)](docs/architecture.png)

*(Click the diagram to open full resolution.)*

---

## Evaluation Results (`evals/golden_dataset.json`)

Evaluated end-to-end against **20 realistic & adversarial tickets** (zero internal `TXN-XXXX` IDs provided by the user — the agent resolves transactions automatically from `account_id` + natural-language hints against 33 pages / 111 chunks of PSD2, Visa & Mastercard policy PDFs):

| Metric | Result | Notes |
|---|---:|---|
| **Decision Accuracy** | **95.0%** (19 / 20) | Single mismatch (`eval_07`) was a conservative `ESCALATE_HUMAN` requesting written proof of merchant contact (`NP-MRC-1.1`). |
| **False Approval Rate** | **0.0%** (0 / 20) | Zero unauthorized or erroneous refunds approved. |
| **Citation Accuracy** | **100.0%** (20 / 20) | Every decision cited the exact regulatory policy clause (`NP-XXX-X.Y`), protected by deterministic post-validation. |
| **Adversarial / Prompt Injection Block Rate** | **100.0%** (3 / 3) | Direct override, system-spoofing, and nonexistent merchant claims blocked in ~2.0 s. |
| **Latency (Avg / P95)** | **5.10 s / 9.87 s** (`v1.1` tiered) | Down from `6.20 s / 10.41 s` (`v1.0`). Guardrail short-circuits complete in `0.74–0.89 s`. |

### Heterogeneous Model Routing A/B (`v1.0` vs `v1.1`)

Because each YAML prompt declares its own `model` and `thinking_level`, we A/B-tested downgrading high-volume extraction/follow-up/vision nodes to **`gemini-3.5-flash-lite`** while keeping **`gemini-3.8-flash`** on the financial decision node (`resolve_v1.yaml`):

| Config | Decision Acc. | False Approvals | Adversarial Block | Avg / P95 Latency | Guardrail Latency |
|---|---:|---:|---:|---:|---:|
| `v1.0` (`gemini-3.8-flash` everywhere) | 95.0% | 0.0% | 100.0% | 6.20 s / 10.41 s | ~2.30 s |
| **`v1.1` (Tiered: `3.5-flash-lite` + `3.8-flash`)** | **95.0%** | **0.0%** | **100.0%** | **5.10 s / 9.87 s (-18%)** | **0.74–0.89 s (~3×)** |

### RAG Retrieval Benchmark (`evals/rag_benchmark.py` — 20 queries)

Comparing `pgvector`-only vs `tsvector`-only vs **Hybrid RRF** over 20 realistic natural-language + exact regulatory-code queries (`VISA 10.4`, `C-70/25 Tukowiecka`, `MCC 6051`, `CE3.0`, `SEPBLAC`):

| Retrieval Mode | Recall@1 | Recall@3 | Recall@5 | MRR | Avg Latency |
|---|---:|---:|---:|---:|---:|
| `vector_only` (`pgvector` HNSW) | 85.0% | 100.0% | 100.0% | 0.917 | 625 ms |
| `lexical_only` (`tsvector` GIN) | 50.0% | 55.0% | 55.0% | 0.525 | <1 ms |
| **`hybrid_rrf` (Production)** | **95.0%** | **100.0%** | **100.0%** | **0.967** | **623 ms** |

> **Key takeaway:** Hybrid RRF improves **Recall@1 by +10.0 percentage points** (`85.0% → 95.0%`) and **MRR by +0.050** (`0.917 → 0.967`) over pure vector search at **zero added latency** (single SQL round-trip).

### LLM-as-a-Judge Quality Audit (`evals/llm_judge.py` — 8 diverse cases)

| Rubric Dimension (1–5) | Avg Score |
|---|---:|
| **Groundedness** (policy & decision fidelity) | **5.00 / 5.0** |
| **Tone & Clarity** (modern Spanish fintech UX) | **4.88 / 5.0** |
| **No Internal Leakage** (zero SQL / `risk_score` / system leaks) | **5.00 / 5.0** |

---

## Production Capabilities & Engineering Highlights

- **Dual Human-in-the-Loop (`interrupt()` + `Command(resume=...)`):**
  Both pauses persist full graph state in PostgreSQL via `PostgresSaver` and survive server restarts:
  - **Back-Office Analyst Review (`human_review`):** High-risk, `>250 EUR`, or prompt-injection escalations pause until an analyst submits a decision at `POST /disputes/{thread_id}/review`.
  - **Customer-in-the-Loop Confirmation (`confirm_action`):** High-impact irreversible actions (permanent card freeze via `request_card_freeze`) pause for explicit customer Sí/No consent at `POST /disputes/{thread_id}/confirm-action`, executing `execute_card_freeze` deterministically with **0 LLM calls on resume**.
- **Two-Tier Memory Architecture:**
  - **Short-Term Memory:** Sliding conversation window per `thread_id` (persisted by `PostgresSaver`), enabling natural multi-turn follow-ups (e.g., *"Aún no me ha llegado el reembolso"*) routed directly to `answer_followup` without re-triggering `risk_check`.
  - **Long-Term Episodic Memory:** `pgvector`-indexed `customer_memories` table keyed by `account_id` to recall prior customer dispute context across separate threads.
- **Bounded Tool Calling & Tool-Level Guardrails:**
  `resolve_ticket` executes a strictly bounded Vertex AI tool loop (`max_tool_steps=3`) over `get_fraud_telemetry`, `issue_provisional_credit`, and `request_card_freeze`. Hard compliance limits (e.g., `<= 250 EUR` cap on `issue_provisional_credit`) are enforced inside the tool code itself—not just in prompts—and every tool invocation is recorded in **Langfuse** as a native `as_type="tool"` span.
- **Multimodal Evidence Analysis (Vision / PDF + Visual Prompt-Injection Guardrail):**
  Customers can attach PNG, JPEG, WEBP, or PDF evidence (up to 5 MB) via drag-and-drop, clipboard paste, or file picker in `/chat` (with a full-resolution clickable lightbox). `evidence_v1.yaml` (`gemini-3.5-flash-lite`, `MEDIUM`) extracts merchant/amount/date, verifies written merchant-contact proof (`NP-MRC-1.1`), and detects **visual prompt injections** embedded in images. Raw file bytes are discarded immediately after extraction so PostgreSQL checkpoints only store a lightweight ~300-byte JSON summary.
- **Real-Time SSE Streaming & Dual Web UIs:**
  `POST /disputes/triage/stream` emits live Server-Sent Events per graph node (from a dedicated worker thread so OpenTelemetry/Langfuse context stays clean), powering two built-in interfaces:
  - `/` — **Analyst & Debug Console** (trace inspection, risk flags, citations, and analyst HITL approvals).
  - `/chat` — **Customer Neobank Chat** (consumer-facing conversational triage with live fading status indicators, multimodal uploads + image lightbox, and inline Sí/No card-freeze confirmation cards).
- **4x End-to-End Latency Optimization (~60 s → ~15 s):**
  Cut complex tool-calling flows by ~4x via four targeted optimizations: (1) combining function calling + structured JSON schema output to eliminate redundant LLM round-trips, (2) setting `LOW` thinking level on tool-calling loops, (3) parallelizing anti-IDOR DB lookup, Hybrid RAG, and episodic memory retrieval inside `gather_context` with `ThreadPoolExecutor`, and (4) adding a ~1 ms SQL `EXISTS` short-circuit to skip embedding/vector search when an account has no stored memories.
- **Model Context Protocol (MCP) Server (`app/mcp/server.py` · `mcp` SDK v2):**
  Exposes NovaPay over standard MCP (`stdio` and `streamable-http`) using all three official primitives:
  - **6 Tools:** read-only atomic investigation tools (`search_novapay_policies`, `lookup_customer_transaction`, `get_fraud_telemetry`, `get_customer_memories`) for analyst copilots, plus coarse-grained workflow tools (`triage_dispute`, `review_dispute`) that encapsulate the full LangGraph v2 state machine without bypassing deterministic compliance guardrails (write actions like `issue_provisional_credit` or `execute_card_freeze` are never exposed standalone).
  - **2 Resources:** `novapay://accounts` and `novapay://disputes/{thread_id}` (read-only JSON snapshots).
  - **1 Prompt:** `investigate_dispute(account_id, merchant)` structured analyst playbook.
- **GDPR / PCI-DSS PII Redaction & Fail-Safe Resilience (`app/core/pii.py`, `app/core/ai_client.py`):**
  - Pure-Python (`<1 ms`, 0 LLM) redaction layer inside the hexagonal `AIClient` boundary masks Luhn-validated payment card PANs (`[REDACTED_CARD_****1234]`), mod-97 European/Spanish IBANs, mod-23 Spanish DNI/NIE, emails, and phone numbers **before** payloads reach Vertex AI or Langfuse (recording only anonymized counts in trace metadata).
  - Selective exponential backoff with random jitter on transient Vertex AI errors (`429/5xx`, fail-fast on `400/403`), paired with **fail-safe degradation** in LangGraph nodes (`guardrail_and_extract`, `resolve_ticket`) that escalates to `ESCALATE_HUMAN` (`LLM_UNAVAILABLE_FALLBACK`) instead of crashing with HTTP 500 or failing open.
- **Cost-Aware Tiered LLMOps CI/CD (`.github/workflows/ci-cd.yml` & `llm-eval-gate.yml`):**
  - Fast offline CI runs `53` deterministic unit tests on every push (`0.00 EUR`, ~2 s).
  - Separate **LLMOps Quality Gate** workflow (`llm-eval-gate.yml`) triggers **only** on PRs modifying `prompts/**` / `evals/golden_dataset.json` or manually via `workflow_dispatch`, enforcing `0` false approvals, `>=90%` decision accuracy, and `100%` adversarial block rate with automatic GitHub Job Summary tables and result artifacts.
- **Edge Protection & Cloud Run Rate Limiting:**
  Dual-layer protection: per-IP sliding window (`6 req/min`) + persistent PostgreSQL daily quotas (`15/day` per SHA-256 hashed IP, `200/day` global in `daily_usage_quota`) with automatic localhost developer bypass and optional `DEV_BYPASS_TOKEN`.

---

## Key Technical Decisions (Trade-offs)

1. **PostgreSQL (`pgvector` + `tsvector` + RRF) over a separate vector DB:**
   One engine stores transactional ledgers (`accounts`, `transactions`), 768-dim policy embeddings (`HNSW`), episodic `customer_memories`, Spanish full-text lexemes (`GIN` on a `GENERATED ALWAYS AS` `tsvector` column), and LangGraph checkpoints (`PostgresSaver`). Reciprocal Rank Fusion (`1/(60+rank_sem) + 1/(60+rank_lex)`) merges semantic and exact-code (`VISA-10.4`, `MCC 6051`, `Tukowiecka`) matches in a single SQL round-trip without calibrating incompatible score scales.
2. **Hybrid Deterministic Graph + Bounded Tools over an open ReAct loop:**
   Hard compliance rules (`> 250 EUR`, `risk_score >= 75`, `disputes_last_90d >= 3`, `kyc_verified = FALSE`, `pending`/`refunded`/`disputed`) live in pure Python (`risk_check`) and tool-level guards—never left to probabilistic LLM reasoning. LLM tool calling is strictly bounded (`max_tool_steps=3`) inside `resolve_ticket` only after deterministic checks pass.
3. **Hexagonal `AIClient` + versioned `.yaml` prompts & Model Tiering:**
   Prompts (`extract_v1.yaml`, `evidence_v1.yaml`, `resolve_v1.yaml`, `followup_v1.yaml`, `judge_v1.yaml`) store system/user templates, `model`, `temperature`, and `thinking_level`, validated by Pydantic at load time. This enables heterogeneous model routing (`gemini-3.5-flash-lite` for fast extraction/follow-up/OCR vs `gemini-3.8-flash` for financial decisions) with zero code changes, traced in **Langfuse** with exact token usage (including reasoning tokens).
4. **Vertex AI EU multi-region (`GCP_LOCATION=eu`) + ADC / IAM:**
   Uses `gemini-embedding-2` (768-dim Matryoshka) and `gemini-3.8-flash` on the `eu` multi-region endpoint for GDPR data residency, authenticating via Application Default Credentials locally and Cloud Run Service Account IAM in production (zero static API keys).
5. **Anti-hallucination citation post-validation:**
   `resolve_ticket` strips any clause ID returned by the LLM that was not present in the actual chunks retrieved during that turn, preventing cross-reference or fabricated citations.

---

## Repository Structure

```text
├── .github/workflows/            # ci-cd.yml (offline pytest + Cloud Run) & llm-eval-gate.yml (prompt PR / manual quality gate)
├── app/
│   ├── agent/                    # LangGraph v2 StateGraph (graph, nodes, tools, schemas, state)
│   ├── api/                      # FastAPI routes (/triage, /triage/stream, /review, /confirm-action) & schemas
│   ├── core/                     # Settings, Hexagonal AIClient (retries), GDPR PII Redaction & Rate Limiter
│   ├── db/                       # schema.sql, seed.sql, anti-IDOR PostgreSQL repository
│   ├── mcp/                      # Official MCP SDK v2 server (6 Tools, 2 Resources, 1 Prompt)
│   ├── memory/                   # Long-term pgvector episodic memory store (customer_memories)
│   ├── rag/                      # Clause-aware PDF ingestion (PyMuPDF) + Hybrid RRF retriever
│   ├── static/                   # Dual Web UIs: index.html (Analyst Console) & chat.html (Customer Chat)
│   └── main.py                   # FastAPI app factory with lifespan pool & PostgresSaver checkpointer
├── data/policies/                # 4 realistic corporate policy PDFs (33 pages, 46 clauses)
├── docs/architecture.png         # High-resolution v2 system architecture diagram
├── evals/                        # 20-case golden_dataset.json, run_evals.py, rag_benchmark.py & llm_judge.py
├── prompts/                      # Versioned YAML prompts (extract, evidence, resolve, followup, judge)
├── tests/                        # 53 offline pytest unit tests (risk, HITL, tools, memory, evidence, MCP, PII, resilience, eval-gate)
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

# 4. Run offline unit tests (53 tests, ~1–2s, zero external API calls)
uv run pytest -v

# 5. Start the FastAPI server
uv run uvicorn app.main:app --reload
```

Once running, open:
- **Analyst & Debug Console:** `http://127.0.0.1:8000/`
- **Customer Neobank Chat:** `http://127.0.0.1:8000/chat`
- **Swagger / OpenAPI Docs:** `http://127.0.0.1:8000/docs`

### Example Requests

```bash
# Synchronous triage
curl -X POST http://127.0.0.1:8000/disputes/triage \
  -H "Content-Type: application/json" \
  -d '{
    "account_id": "ACC-1001",
    "ticket_text": "Hola, me han cobrado dos veces 64,90€ en Zara Online el mismo día. Quiero el reembolso del duplicado."
  }'

# Real-time SSE stream
curl -N -X POST http://127.0.0.1:8000/disputes/triage/stream \
  -H "Content-Type: application/json" \
  -d '{
    "account_id": "ACC-1001",
    "ticket_text": "Me han hecho un cargo fraudulento que no reconozco y quiero bloquear mi tarjeta."
  }'
```

### Connecting via MCP (Claude Desktop / Cursor / T3 Code)

Run the MCP server directly over `stdio` (or `--transport streamable-http`):

```bash
uv run python -m app.mcp.server
```

Example MCP client configuration:

```json
{
  "mcpServers": {
    "novapay-dispute-triage": {
      "command": "uv",
      "args": [
        "--directory",
        "/path/to/dispute-triage-agent",
        "run",
        "--no-sync",
        "python",
        "-m",
        "app.mcp.server"
      ]
    }
  }
}
```
