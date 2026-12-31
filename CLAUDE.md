# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

NovaPay dispute and fraud triage agent: FastAPI + LangGraph + PostgreSQL (pgvector) + Vertex AI (Gemini) + Langfuse. Code, docstrings and comments are in English; prompts, customer-facing messages, `force_reason` strings and API error details for customers are in Spanish (addressing the customer as "tú").

## Commands

Run everything from the repo root: prompts, policies and eval paths are relative to the working directory. Python 3.12, managed with `uv`. No linter or type checker is configured.

```powershell
uv sync
uv run pytest -v                                   # offline: no DB, no LLM, no .env needed
uv run pytest tests/test_risk_rules.py -v          # one file
uv run pytest tests/test_hitl.py::test_hitl_pauses_on_escalation_and_resumes_to_human_approved

# Local stack (copy .env.example to .env first; Vertex AI uses ADC, not an API key)
docker compose up -d                               # Postgres on 5432, Adminer on 8081
Get-Content -Raw app/db/schema.sql | docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
Get-Content -Raw app/db/seed.sql   | docker compose exec -T db sh -c 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"'
uv run python -m app.rag.ingest                    # embed the policy PDFs into policy_chunks
uv run uvicorn app.main:app --reload               # / analyst console, /chat customer UI, /docs
uv run python -m app.mcp.server                    # MCP over stdio (--transport streamable-http)
```

These call Vertex AI (billed), need the populated DB, and overwrite the committed `evals/*_results.json`:

```powershell
uv run python -m evals.run_evals                   # add --enforce-gate to exit 1 on threshold violations
uv run python -m evals.rag_benchmark
uv run python -m evals.llm_judge
```

`run_evals` and `llm_judge` are isolated from app state by an in-memory checkpointer, per-run thread IDs and `NOVAPAY_EVAL_MODE=1`, which disables `customer_memories` reads and writes and `dispute_actions` writes. Any new persistent side effect should honor that flag too. In this mode `issue_provisional_credit` returns `RECORDED_IN_MEMORY` instead of `EXECUTED`.

There is no migration tool: `schema.sql` is all `CREATE ... IF NOT EXISTS`, so changing an existing table requires a manual `ALTER` as well as the file edit. LangGraph's checkpoint tables are created separately by `checkpointer.setup()`.

## Graph flow (`app/agent/graph.py`, `nodes.py`)

```
guardrail_and_extract ─┬─ injection / LLM or evidence down ► escalate_human ─► human_review (interrupt)
                       ├─ follow-up on a decided case ─────► answer_followup
                       └─ gather_context ─► risk_check ─┬► escalate_human
                                                        ├► deterministic_reject
                                                        └► resolve_ticket ─┬► human_review (interrupt)
                                                                           ├► confirm_action (interrupt)
                                                                           └► END
```

- **Compliance rules are Python, not prompts.** `risk_check` sets `force_decision` / `force_citations` / `force_reason` before any policy LLM call. The 250 EUR limit exists twice on purpose: `AUTO_APPROVE_MAX_EUR` (nodes.py) and `MAX_TOOL_PROVISIONAL_CREDIT_EUR` (tools.py). Change both.
- **State persists across turns of a `thread_id`.** A node must explicitly reset per-turn fields (as `guardrail_and_extract` does for `tools_called`, `pending_action` and `force_*`). `evidence_analysis` is different: valid evidence deliberately persists, so callers must omit the key (not pass `None`) when there is no new attachment. `guardrail_and_extract` sets it to `None` when it is flagged `evidence_unavailable` or `prompt_injection_detected`, so one bad attachment does not force escalation on every later turn. Anything the analyst needs from the purged evidence (filename, summary, red flags) must be copied into `force_reason` first, which reaches them as `internal_reasoning`.
- **Two different human-in-the-loop pauses**, resumed with different payloads: `human_review` takes `{"action", "analyst_notes"}` via `/disputes/{id}/review`; `confirm_action` takes `{"confirmed"}` via `/disputes/{id}/confirm-action`. A resumed node re-runs from its start, so keep side effects after `interrupt()`. Every resume path must check that the expected node is in `snapshot.next` (the API returns 409, `resume_triage` raises `ValueError`); otherwise one pause can be resumed with the other's payload.
- **Card freeze is staged.** The LLM's `request_card_freeze` only fills `pending_action`, which is kept only if the decision is `AUTO_APPROVE`; `execute_card_freeze` runs after the customer confirms.
- **Citations are filtered** in `resolve_ticket` to clause IDs (`NP-XXX-N.N`) actually retrieved in that turn. Deterministic nodes hardcode their clause IDs, which must match the PDFs in `data/policies/`.
- **Pydantic models stored in state** must be added to `ALLOWED_CHECKPOINT_MODULES` in `graph.py`. Attachment bytes are analyzed before the graph runs and must never enter state.

## LLM access

Text generation goes through `AIClient` (`app/core/ai_client.py`), which handles PII redaction, retries and Langfuse tracing. After retries it raises `AIClientUnavailableError`, and every caller in the request path must degrade safely instead of failing:

- `guardrail_and_extract` and `resolve_ticket` escalate to a human.
- `_analyze_attachment` (routes.py) returns a stub with `evidence_unavailable`, which `guardrail_and_extract` turns into an escalation.
- `answer_followup` returns a canned status reply and keeps the prior decision. Customer text must never contain raw decision values such as `AUTO_APPROVE`; a new `DecisionType` needs an entry in its `friendly_status` map.
- `gather_context` turns any policy retrieval error into a forced escalation, which `risk_check` passes through before its own rules.

Embeddings bypass `AIClient` and call `google.genai` directly, without Langfuse tracing. `embed_query` (rag/retriever.py) does its own redaction and retries; `_embed_memory_text` (memory/store.py) redacts but does not retry; `rag/ingest.py` does neither. New embedding calls on customer text must call `redact_pii` themselves.

Memory reads and writes, and `_record_action` in tools.py, swallow exceptions and return an empty or false result, so check return values (and that `NOVAPAY_EVAL_MODE` is unset) when debugging missing rows.

Each `prompts/*.yaml` selects its own `model`, `temperature` and `thinking_level`; the YAML model wins over `LLM_MODEL`. Every `{{ var }}` in the user template must be supplied by the caller or rendering raises. Prompts are cached in memory, so restart the server after editing one.

## Entry points

The graph is driven from several places that need to stay consistent: `/disputes/triage`, `/disputes/triage/stream` (near-duplicate logic, with SSE status labels keyed by node name), `run_triage` / `resume_triage` in `graph.py` (used by the MCP server), and the eval scripts. Renaming or adding a node usually means updating the streaming handler.

The MCP server is a thin adapter. It deliberately does not expose write actions (credit, freeze) as standalone tools, and in stdio mode nothing may print to stdout.

Transaction lookups and memories are scoped by `account_id` (anti-IDOR); preserve that in new queries.

## Tests

Tests build the real graph with `MemorySaver` and a fake AI client, and monkeypatch `find_transaction_context`, `retrieve_policies`, `retrieve_customer_memories` and `save_customer_memory` **on `app.agent.nodes`**, where they are imported. `resolve_ticket` falls back to `run_structured` when the fake has no `run_with_tools`.

## CI

- `ci-cd.yml`: offline tests on pushes and PRs to `main`. Cloud Run deploy runs from `main` only if the repo variable `ENABLE_CLOUD_RUN_DEPLOY` is `true`.
- `llm-eval-gate.yml`: paid golden-dataset evals, on PRs touching `prompts/**` or `evals/golden_dataset.json`, or manually. Requires 0 false approvals, at least 90% decision accuracy and 100% adversarial block rate. Changes to node or retrieval code do not trigger it.
