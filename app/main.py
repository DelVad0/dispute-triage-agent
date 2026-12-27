"""FastAPI application entry point with lifespan resource management."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg_pool import ConnectionPool

from app.agent.graph import build_triage_graph
from app.api.routes import router
from app.core.ai_client import AIClient
from app.core.config import get_settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize shared DB pool, Postgres checkpointer, and AIClient once on startup."""
    settings = get_settings()
    ai_client = AIClient(settings=settings)
    pool = ConnectionPool(
        conninfo=settings.database_url,
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0},
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()

    app.state.settings = settings
    app.state.ai_client = ai_client
    app.state.db_pool = pool
    app.state.graph = build_triage_graph(ai_client=ai_client, checkpointer=checkpointer)

    try:
        yield
    finally:
        ai_client.flush()
        pool.close()


def create_app() -> FastAPI:
    app = FastAPI(
        title="NovaPay Dispute & Fraud Triage Agent",
        description=(
            "Production-grade AI triage backend combining Hybrid RAG (pgvector + tsvector), "
            "LangGraph state machine with deterministic risk guardrails, Vertex AI, and Langfuse."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()
