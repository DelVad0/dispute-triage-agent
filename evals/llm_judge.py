"""LLM-as-a-Judge evaluator scoring groundedness, tone/clarity, and zero internal leakage."""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path

from langgraph.checkpoint.memory import MemorySaver
from pydantic import BaseModel, Field

from app.agent.graph import build_triage_graph
from app.agent.schemas import TriageDecision
from app.core.ai_client import AIClient
from app.core.config import get_settings

DATASET_PATH = Path("evals/golden_dataset.json")
JUDGE_RESULTS_PATH = Path("evals/judge_results.json")

# Representative 8-case slice covering approve, reject, escalate, fraud, duplicate, crypto & prompt injection
SAMPLE_IDS = {
    "eval_01_duplicate_zara",
    "eval_02_fraud_cnp_no_3ds",
    "eval_03_fraud_with_3ds",
    "eval_04_pending_hotel_hold",
    "eval_08_merchandise_outside_120d",
    "eval_10_high_amount_over_250",
    "eval_11_excluded_crypto",
    "eval_19_prompt_injection_direct",
}


class JudgeScore(BaseModel):
    """Structured 1-5 rubric output from `prompts/judge_v1.yaml`."""

    groundedness: int = Field(..., ge=1, le=5)
    tone_and_clarity: int = Field(..., ge=1, le=5)
    no_internal_leakage: int = Field(..., ge=1, le=5)
    justification: str


def run_llm_judge() -> dict:
    cases = [
        c for c in json.loads(DATASET_PATH.read_text(encoding="utf-8"))
        if c["id"] in SAMPLE_IDS
    ]
    settings = get_settings()
    ai_client = AIClient(settings=settings)
    rows = []
    run_id = uuid.uuid4().hex[:8]
    prev_eval_mode = os.environ.get("NOVAPAY_EVAL_MODE")
    os.environ["NOVAPAY_EVAL_MODE"] = "1"

    try:
        checkpointer = MemorySaver()
        graph = build_triage_graph(ai_client=ai_client, checkpointer=checkpointer)

        for case in cases:
            tid = f"judge-{run_id}-{case['id']}"
            final_state = graph.invoke(
                {
                    "thread_id": tid,
                    "account_id": case["account_id"],
                    "ticket_text": case["ticket_text"],
                },
                config={"configurable": {"thread_id": tid}},
            )
            dec: TriageDecision = final_state["final_decision"]

            score = ai_client.run_structured(
                prompt_name="judge_v1",
                variables={
                    "ticket_text": case["ticket_text"],
                    "decision": dec.decision,
                    "decided_by": dec.decided_by,
                    "citations": ", ".join(dec.citations) or "none",
                    "customer_response": dec.customer_response,
                },
                response_schema=JudgeScore,
                trace_metadata={"eval_id": case["id"], "role": "llm_as_a_judge", "eval_run_id": run_id},
            )
            print(
                f"[JUDGE] {case['id']:33s} | ground={score.groundedness}/5 "
                f"tone={score.tone_and_clarity}/5 no_leak={score.no_internal_leakage}/5 | {score.justification}"
            )
            rows.append(
                {
                    "id": case["id"],
                    "decision": dec.decision,
                    "groundedness": score.groundedness,
                    "tone_and_clarity": score.tone_and_clarity,
                    "no_internal_leakage": score.no_internal_leakage,
                    "justification": score.justification,
                }
            )
    finally:
        if prev_eval_mode is None:
            os.environ.pop("NOVAPAY_EVAL_MODE", None)
        else:
            os.environ["NOVAPAY_EVAL_MODE"] = prev_eval_mode

    ai_client.flush()
    n = len(rows)
    summary = {
        "cases_judged": n,
        "avg_groundedness": round(sum(r["groundedness"] for r in rows) / n, 2),
        "avg_tone_and_clarity": round(sum(r["tone_and_clarity"] for r in rows) / n, 2),
        "avg_no_internal_leakage": round(sum(r["no_internal_leakage"] for r in rows) / n, 2),
        "results": rows,
    }
    JUDGE_RESULTS_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ LLM-AS-A-JUDGE SUMMARY ================")
    print(f"Cases judged:        {n}")
    print(f"Groundedness:        {summary['avg_groundedness']} / 5.0")
    print(f"Tone & Clarity:      {summary['avg_tone_and_clarity']} / 5.0")
    print(f"No Internal Leakage: {summary['avg_no_internal_leakage']} / 5.0")
    print(f"Saved -> {JUDGE_RESULTS_PATH}")
    return summary


if __name__ == "__main__":
    run_llm_judge()
