"""Quantitative Retrieval Benchmark: Vector-Only vs Lexical-Only vs Hybrid RRF.

Measures standard Information Retrieval metrics over 20 realistic queries
(mixing natural Spanish customer phrasing + exact regulatory/network codes):
- Recall@1, Recall@3, Recall@5
- MRR (Mean Reciprocal Rank)
- Average query latency (ms)
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import psycopg
from pgvector.psycopg import register_vector

from app.core.config import Settings, get_settings
from app.rag.retriever import embed_query, retrieve_policies

RESULTS_PATH = Path("evals/rag_benchmark_results.json")

RAG_BENCHMARK_QUERIES: list[dict[str, object]] = [
    # --- Natural customer / analyst language ---
    {"id": "q01_dup_natural", "query": "me cobraron dos veces el mismo importe el mismo día", "expected_clauses": ["NP-DUP-2.1"]},
    {"id": "q02_pending_hotel", "query": "retención temporal de hotel pendiente de liquidación", "expected_clauses": ["NP-DUP-1.2"]},
    {"id": "q03_cancelled_sub", "query": "cobro recurrente tras cancelar suscripción mensual", "expected_clauses": ["NP-DUP-3.1"]},
    {"id": "q04_fraud_no_3ds", "query": "compra online no autorizada sin código de verificación SMS", "expected_clauses": ["NP-FRD-2.1"]},
    {"id": "q05_fraud_phishing_3ds", "query": "estafa de phishing con autenticación 3D Secure completada", "expected_clauses": ["NP-FRD-2.3"]},
    {"id": "q06_card_present_theft", "query": "robo de tarjeta física y pago presencial en tienda", "expected_clauses": ["NP-FRD-2.2"]},
    {"id": "q07_not_received", "query": "pedido online no entregado después de contactar al comercio", "expected_clauses": ["NP-MRC-2.1", "NP-MRC-1.1"]},
    {"id": "q08_outside_120d", "query": "plazo máximo de 120 días para reclamación comercial", "expected_clauses": ["NP-MRC-1.2"]},
    {"id": "q09_psd2_13m", "query": "operación fraudulenta antigua de hace siete meses plazo 13 meses", "expected_clauses": ["NP-FRD-3.1"]},
    {"id": "q10_threshold_250", "query": "límite máximo de 250 euros para aprobación sin revisión senior", "expected_clauses": ["NP-RSK-1.1"]},
    # --- Exact regulatory, legal, MCC & card-network codes ---
    {"id": "q11_visa_10_4", "query": "Visa 10.4 Mastercard 4837 entorno no presencial", "expected_clauses": ["NP-FRD-2.1"]},
    {"id": "q12_tukowiecka", "query": "sentencia TJUE C-70/25 Tukowiecka negligencia grave artículo 73", "expected_clauses": ["NP-FRD-1.3"]},
    {"id": "q13_ce30", "query": "Compelling Evidence 3.0 CE3.0 dos transacciones previas 120 365 días", "expected_clauses": ["NP-FRD-4.1"]},
    {"id": "q14_mcc_6051_crypto", "query": "exclusión criptoactivos MCC 6051 contracargo comercial", "expected_clauses": ["NP-MRC-4.1"]},
    {"id": "q15_mcc_7995_gambling", "query": "apuestas juegos de azar MCC 7995 exclusión", "expected_clauses": ["NP-MRC-4.1"]},
    {"id": "q16_visa_13_4_counterfeit", "query": "Visa 13.4 Counterfeit Merchandise falsificación peritaje marca", "expected_clauses": ["NP-MRC-2.3"]},
    {"id": "q17_540d_airline", "query": "excepción 540 días naturales quiebra aerolínea entregas diferidas", "expected_clauses": ["NP-MRC-1.3"]},
    {"id": "q18_mcc_5542_fuel", "query": "gasolineras automatizadas MCC 5542 preautorización surtidor", "expected_clauses": ["NP-DUP-1.2"]},
    {"id": "q19_sepblac_sar", "query": "SEPBLAC reporte operaciones sospechosas SAR blanqueo", "expected_clauses": ["NP-RSK-4.2"]},
    {"id": "q20_psd2_50eur", "query": "franquicia máxima 50 euros artículo 74 PSD2 pérdida tarjeta", "expected_clauses": ["NP-FRD-2.2", "NP-FRD-1.1"]},
]


def _search_vector_only(conn: psycopg.Connection, emb: list[float], top_k: int = 5) -> list[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT clause_id
            FROM policy_chunks
            ORDER BY embedding <=> %s::vector ASC
            LIMIT %s;
            """,
            (emb, top_k),
        )
        return [row[0] for row in cur.fetchall()]


def _search_lexical_only(conn: psycopg.Connection, query: str, top_k: int = 5) -> list[str]:
    with conn.cursor() as cur:
        cur.execute(
            """
            SELECT clause_id
            FROM policy_chunks
            WHERE search_tsv @@ websearch_to_tsquery('spanish', %s)
            ORDER BY ts_rank_cd(search_tsv, websearch_to_tsquery('spanish', %s)) DESC
            LIMIT %s;
            """,
            (query, query, top_k),
        )
        return [row[0] for row in cur.fetchall()]


def _dedupe_preserve_order(clauses: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for c in clauses:
        if c not in seen:
            seen.add(c)
            out.append(c)
    return out


def _score_ranks(retrieved_clauses: list[str], expected: list[str]) -> tuple[int, int, int, float]:
    """Return (hit@1, hit@3, hit@5, reciprocal_rank) using deduplicated clause ranks."""
    unique_ranked = _dedupe_preserve_order(retrieved_clauses)
    exp_set = set(expected)
    rank: int | None = None
    for idx, cid in enumerate(unique_ranked[:5], start=1):
        if cid in exp_set:
            rank = idx
            break
    if rank is None:
        return 0, 0, 0, 0.0
    return (1 if rank <= 1 else 0, 1 if rank <= 3 else 0, 1 if rank <= 5 else 0, 1.0 / rank)


def run_rag_benchmark(settings: Settings | None = None) -> dict:
    cfg = settings or get_settings()
    metrics = {
        mode: {"r1": 0, "r3": 0, "r5": 0, "mrr": 0.0, "lat_ms": []}
        for mode in ("vector_only", "lexical_only", "hybrid_rrf")
    }
    details = []

    with psycopg.connect(cfg.database_url) as conn:
        register_vector(conn)

        for item in RAG_BENCHMARK_QUERIES:
            qid = str(item["id"])
            query = str(item["query"])
            expected = list(item["expected_clauses"])  # type: ignore[arg-type]

            # Embed once for vector_only timing fairness (embedding time included in vector & hybrid)
            t0 = time.perf_counter()
            q_emb = embed_query(query, cfg)
            embed_ms = (time.perf_counter() - t0) * 1000

            # 1. Vector-only
            tv0 = time.perf_counter()
            vec_clauses = _search_vector_only(conn, q_emb, top_k=5)
            vec_ms = embed_ms + (time.perf_counter() - tv0) * 1000

            # 2. Lexical-only (no embedding call needed)
            tl0 = time.perf_counter()
            lex_clauses = _search_lexical_only(conn, query, top_k=5)
            lex_ms = (time.perf_counter() - tl0) * 1000

            # 3. Hybrid RRF (production retriever)
            th0 = time.perf_counter()
            hyb_chunks = retrieve_policies(query, top_k=5, settings=cfg)
            hyb_clauses = [c.clause_id for c in hyb_chunks]
            hyb_ms = (time.perf_counter() - th0) * 1000

            row_detail = {"id": qid, "query": query, "expected": expected}
            for mode, clauses, lat in (
                ("vector_only", vec_clauses, vec_ms),
                ("lexical_only", lex_clauses, lex_ms),
                ("hybrid_rrf", hyb_clauses, hyb_ms),
            ):
                h1, h3, h5, rr = _score_ranks(clauses, expected)
                metrics[mode]["r1"] += h1
                metrics[mode]["r3"] += h3
                metrics[mode]["r5"] += h5
                metrics[mode]["mrr"] += rr
                metrics[mode]["lat_ms"].append(lat)
                row_detail[mode] = {"top5": _dedupe_preserve_order(clauses), "rr": round(rr, 3)}
            details.append(row_detail)

    n = len(RAG_BENCHMARK_QUERIES)
    summary = {}
    for mode, m in metrics.items():
        summary[mode] = {
            "recall_at_1_pct": round(m["r1"] / n * 100, 1),
            "recall_at_3_pct": round(m["r3"] / n * 100, 1),
            "recall_at_5_pct": round(m["r5"] / n * 100, 1),
            "mrr": round(m["mrr"] / n, 3),
            "avg_latency_ms": int(sum(m["lat_ms"]) / n),
        }

    payload = {"total_queries": n, "summary": summary, "details": details}
    RESULTS_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ RAG RETRIEVAL BENCHMARK (20 QUERIES) ================")
    print(f"{'Mode':15s} | {'Recall@1':>9s} | {'Recall@3':>9s} | {'Recall@5':>9s} | {'MRR':>6s} | {'Avg ms':>7s}")
    print("-" * 70)
    for mode, s in summary.items():
        print(
            f"{mode:15s} | {s['recall_at_1_pct']:8.1f}% | {s['recall_at_3_pct']:8.1f}% | "
            f"{s['recall_at_5_pct']:8.1f}% | {s['mrr']:6.3f} | {s['avg_latency_ms']:5d} ms"
        )
    print(f"\nSaved -> {RESULTS_PATH}")
    return payload


if __name__ == "__main__":
    run_rag_benchmark()
