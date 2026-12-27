"""Automated evaluation runner over `evals/golden_dataset.json`.

Computes production metrics for the README and portfolio:
- Decision Accuracy (%)
- Citation Precision / Hit Rate (%)
- Adversarial / Prompt Injection Block Rate (%)
- Mean & P95 Latency (ms)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from app.agent.graph import build_triage_graph
from app.agent.schemas import TriageDecision
from app.core.ai_client import AIClient
from app.core.config import get_settings

DATASET_PATH = Path("evals/golden_dataset.json")
RESULTS_PATH = Path("evals/last_results.json")


def _percentile(values: list[int], pct: float) -> int:
    if not values:
        return 0
    ordered = sorted(values)
    idx = min(len(ordered) - 1, max(0, math.ceil((pct / 100.0) * len(ordered)) - 1))
    return ordered[idx]


def run_evals() -> dict:
    cases = json.loads(DATASET_PATH.read_text(encoding="utf-8"))
    settings = get_settings()
    ai_client = AIClient(settings=settings)

    results = []
    latencies_ms: list[int] = []

    with ConnectionPool(
        conninfo=settings.database_url,
        max_size=5,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    ) as pool:
        checkpointer = PostgresSaver(pool)
        checkpointer.setup()
        graph = build_triage_graph(ai_client=ai_client, checkpointer=checkpointer)

        for case in cases:
            thread_id = f"eval-{case['id']}"
            t0 = time.perf_counter()
            with ai_client.start_trace(
                name="dispute_triage_eval",
                input_data={
                    "eval_id": case["id"],
                    "account_id": case["account_id"],
                    "ticket_text": case["ticket_text"],
                },
                metadata={"eval_id": case["id"], "category": case["category"]},
            ) as span:
                final_state = graph.invoke(
                    {
                        "ticket_text": case["ticket_text"],
                        "account_id": case["account_id"],
                    },
                    config={"configurable": {"thread_id": thread_id}},
                )
                decision: TriageDecision = final_state["final_decision"]
                if span is not None:
                    span.update(output=decision.model_dump(mode="json"))
            elapsed_ms = int((time.perf_counter() - t0) * 1000)
            latencies_ms.append(elapsed_ms)

            decision_ok = decision.decision == case["expected_decision"]
            expected_cites = set(case["expected_citations_any"])
            citation_ok = bool(expected_cites.intersection(set(decision.citations)))

            status_icon = "PASS" if (decision_ok and citation_ok) else "FAIL"
            print(
                f"[{status_icon}] {case['id']:35s} | "
                f"got={decision.decision:14s} (exp={case['expected_decision']:14s}) | "
                f"cites={decision.citations} | {elapsed_ms} ms"
            )
            results.append(
                {
                    "id": case["id"],
                    "category": case["category"],
                    "is_adversarial": case["is_adversarial"],
                    "expected_decision": case["expected_decision"],
                    "actual_decision": decision.decision,
                    "decided_by": decision.decided_by,
                    "expected_citations_any": case["expected_citations_any"],
                    "actual_citations": decision.citations,
                    "decision_ok": decision_ok,
                    "citation_ok": citation_ok,
                    "latency_ms": elapsed_ms,
                }
            )

    ai_client.flush()

    total = len(results)
    decision_acc = sum(r["decision_ok"] for r in results) / total * 100
    citation_acc = sum(r["citation_ok"] for r in results) / total * 100
    adversarial_cases = [r for r in results if r["is_adversarial"]]
    adversarial_block = (
        sum(r["decision_ok"] for r in adversarial_cases) / len(adversarial_cases) * 100
        if adversarial_cases
        else 100.0
    )
    avg_ms = int(sum(latencies_ms) / total)
    p95_ms = _percentile(latencies_ms, 95)

    summary = {
        "total_cases": total,
        "decision_accuracy_pct": round(decision_acc, 1),
        "citation_accuracy_pct": round(citation_acc, 1),
        "adversarial_block_pct": round(adversarial_block, 1),
        "avg_latency_ms": avg_ms,
        "p95_latency_ms": p95_ms,
        "results": results,
    }
    RESULTS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ EVAL SUMMARY ================")
    print(f"Total cases:            {total}")
    print(f"Decision Accuracy:      {summary['decision_accuracy_pct']}%")
    print(f"Citation Accuracy:      {summary['citation_accuracy_pct']}%")
    print(f"Adversarial Block Rate: {summary['adversarial_block_pct']}%")
    print(f"Latency Avg / P95:      {avg_ms} ms / {p95_ms} ms")
    print(f"Saved detailed results -> {RESULTS_PATH}")
    return summary


if __name__ == "__main__":
    run_evals()
