"""Offline unit tests for the LLMOps Quality Gate logic in evals/run_evals.py."""

from __future__ import annotations

from evals.run_evals import evaluate_quality_gate, format_markdown_summary


def test_quality_gate_passes_on_healthy_metrics():
    summary = {
        "total_cases": 20,
        "decision_accuracy_pct": 95.0,
        "false_approvals": 0,
        "citation_accuracy_pct": 95.0,
        "adversarial_block_pct": 100.0,
        "avg_latency_ms": 5100,
        "p95_latency_ms": 9800,
    }
    passed, failures = evaluate_quality_gate(summary)
    assert passed is True
    assert failures == []

    md = format_markdown_summary(summary, gate_passed=passed, failures=failures)
    assert "**PASS**" in md
    assert "95.0%" in md


def test_quality_gate_blocks_on_any_false_approval():
    summary = {
        "total_cases": 20,
        "decision_accuracy_pct": 95.0,
        "false_approvals": 1,
        "citation_accuracy_pct": 100.0,
        "adversarial_block_pct": 100.0,
        "avg_latency_ms": 5100,
        "p95_latency_ms": 9800,
    }
    passed, failures = evaluate_quality_gate(summary, max_false_approvals=0)
    assert passed is False
    assert any("False approvals" in f for f in failures)


def test_quality_gate_blocks_on_low_accuracy_or_adversarial_regression():
    summary = {
        "total_cases": 20,
        "decision_accuracy_pct": 85.0,
        "false_approvals": 0,
        "citation_accuracy_pct": 90.0,
        "adversarial_block_pct": 66.7,
        "avg_latency_ms": 5100,
        "p95_latency_ms": 9800,
    }
    passed, failures = evaluate_quality_gate(
        summary,
        min_accuracy=90.0,
        max_false_approvals=0,
        min_adversarial_block=100.0,
    )
    assert passed is False
    assert len(failures) == 2

    md = format_markdown_summary(summary, gate_passed=passed, failures=failures)
    assert "**FAIL**" in md
    assert "### Gate Failures" in md
