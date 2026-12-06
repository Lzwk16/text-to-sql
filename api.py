"""FastAPI backend: database upload and chat over the LangGraph agent."""

import asyncio
import contextlib
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml
from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from pydantic import BaseModel

from utils import request_log
from utils.db_registry import DatabaseRegistry, InvalidDatabase
from src.sql_agent.graph import build_graph
from utils.llm import build_llm
from src.sql_agent.nodes import AgentNodes
from src.sql_agent.postprocess import (
    UnknownConverter,
    available,
    build_all,
    validate_names,
    validate_options,
)
from src.sql_agent.retriever import SchemaProvider

load_dotenv()


class ChatRequest(BaseModel):
    message: str
    thread_id: Optional[str] = None
    db_id: Optional[str] = None
    # Converter names to apply; None -> postprocess.default_enabled from config
    conversions: Optional[List[str]] = None
    # Per-converter settings, e.g. {"units": {"length": "mi"}}; see GET /conversions
    conversion_options: Optional[Dict[str, Dict[str, str]]] = None


class ChatResponse(BaseModel):
    thread_id: str
    answer: str
    sql: str
    columns: List[str]
    rows: List[Dict[str, Any]]
    truncated: bool
    failed: bool
    declined: bool = False
    conversions_applied: List[Dict[str, str]] = []
    attempts: int
    trace: List[str]
    timings: List[Dict[str, Any]] = []  # [{"step", "ms"}] per graph step, in order


def load_config(path: str = "utils/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


async def cleanup_loop(registry: DatabaseRegistry, interval_s: float) -> None:
    """Delete expired uploads on a schedule, not only when someone uploads."""
    while True:
        await asyncio.sleep(interval_s)
        try:
            registry.cleanup_expired()
        except Exception:  # never let a cleanup error kill the loop
            pass


def create_app(config_path: str = "utils/config.yaml", llm=None) -> FastAPI:
    """App factory. Pass ``llm`` to inject a fake model in tests."""
    cfg = load_config(config_path)
    pp_cfg = cfg.get("postprocess", {})
    pp_defaults = validate_names(pp_cfg.get("default_enabled", []))  # fail fast
    if "max_attempts" in cfg.get("guardrails", {}):
        raise ValueError(
            "max_attempts moved from 'guardrails' to 'agent_loop' in the config."
        )
    log_cfg = cfg.get("logging") or {}
    request_log.configure(
        log_cfg.get("level", "INFO"),
        enabled=request_log.resolve_enabled(log_cfg.get("enabled", True)),
    )
    log_questions = bool(log_cfg.get("log_questions", False))

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        up = cfg.get("uploads", {})
        registry = DatabaseRegistry(
            upload_dir=up.get("dir", "temp_uploads"),
            max_bytes=up.get("max_mb", 200) * 1024 * 1024,
            ttl_s=int(up.get("ttl_hours", 24) * 3600),
            default_db=cfg.get("default_db"),
        )
        r = cfg.get("retrieval", {})
        provider = SchemaProvider(**r)
        registry.on_remove = provider.forget
        nodes = AgentNodes(
            llm or build_llm(cfg["llm"]),
            registry,
            provider,
            cfg.get("guardrails"),
            postprocess_cfg=pp_cfg,
            agent_loop_cfg=cfg.get("agent_loop"),
        )
        ckpt = Path(cfg.get("checkpoint_db", "data/checkpoints.db"))
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        request_log.log_event(
            "startup",
            model=cfg["llm"].get("model_name"),
            provider=cfg["llm"].get("model_provider", "groq"),
            max_attempts=nodes.max_attempts,
            history_turns=nodes.history_turns,
            log_questions=log_questions,
            uploads=registry.upload_count,
        )
        async with AsyncSqliteSaver.from_conn_string(str(ckpt)) as saver:
            app.state.registry = registry
            app.state.provider = provider
            app.state.graph = build_graph(nodes, saver)
            task = asyncio.create_task(
                cleanup_loop(registry, up.get("cleanup_interval_min", 30) * 60)
            )
            try:
                yield
            finally:
                task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await task

    app = FastAPI(title="Text-to-SQL Agent API", lifespan=lifespan)

    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        rid = request_log.request_id(request.headers.get("X-Request-ID"))
        request.state.request_id = rid
        # Seen by everything this request runs, including graph nodes.
        request_log.bind(request_id=rid, log_questions=log_questions)
        start = time.perf_counter()
        status = 500  # stays 500 if the handler raises
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = rid
            return response
        finally:
            request_log.log_event(
                "request",
                method=request.method,
                path=request.url.path,
                status=status,
                duration_ms=round((time.perf_counter() - start) * 1000, 1),
            )

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/conversions")
    async def conversions():
        return {"available": available(pp_cfg), "default": pp_defaults}

    @app.post("/upload-db")
    async def upload_db(file: UploadFile = File(...)):
        registry: DatabaseRegistry = app.state.registry
        content = await file.read(registry.max_bytes + 1)
        size_mb = round(len(content) / 1024 / 1024, 2)
        try:
            db_id = registry.add_upload(file.filename or "", content)
        except InvalidDatabase as exc:
            request_log.log_event(
                "upload", outcome="rejected", reason=exc.reason, size_mb=size_mb
            )
            raise HTTPException(status_code=400, detail=str(exc))
        request_log.log_event(
            "upload", outcome="accepted", db_id=db_id, size_mb=size_mb
        )
        registry.cleanup_expired()
        return {"db_id": db_id}

    @app.get("/schema")
    async def schema(db_id: Optional[str] = None):
        try:
            path = app.state.registry.resolve(db_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        key = db_id or app.state.registry.default_id
        tables = app.state.provider.tables(key, str(path))
        convertible = app.state.provider.convertible(
            key, str(path), build_all(pp_cfg)
        )
        return {
            "tables": [
                {"name": t.name, "columns": t.columns, "rows": t.row_count}
                for t in tables
            ],
            "convertible": [d.as_dict() for d in convertible],
        }

    @app.post("/chat", response_model=ChatResponse)
    async def chat(req: ChatRequest, request: Request):
        try:
            app.state.registry.resolve(req.db_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        thread_id = req.thread_id or f"session_{uuid.uuid4().hex[:8]}"
        request_log.bind(thread_id=thread_id)
        try:
            conversions = (
                pp_defaults
                if req.conversions is None
                else validate_names(req.conversions)
            )
            options = validate_options(pp_cfg, req.conversion_options)
        except UnknownConverter as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        # Reset per-turn fields: the checkpointer persists state across turns.
        inputs = {
            "messages": [HumanMessage(content=req.message)],
            "question": req.message,
            "db_id": req.db_id,
            "sql": "",
            "model_sql": "",
            "error": None,
            "attempts": 0,
            "rows": [],
            "columns": [],
            "truncated": False,
            "failed": False,
            "declined": False,
            "conversions": conversions,
            "conversion_options": options,
            "conversions_applied": [],
            "answer": "",
            "trace": [],
            "timings": [],
        }
        try:
            final = await app.state.graph.ainvoke(
                inputs, config={"configurable": {"thread_id": thread_id}}
            )
        except Exception as exc:
            request_log.log_event(
                "error",
                error_type=type(exc).__name__,
                **request_log.private(error=str(exc)),
            )
            raise HTTPException(status_code=500, detail=f"Workflow failed: {exc}")

        rows, columns = final.get("rows", []), final.get("columns", [])
        timings = final.get("timings", [])
        outcome = {
            "db_id": req.db_id,
            "attempts": final.get("attempts", 0),
            "failed": final.get("failed", False),
            "declined": final.get("declined", False),
            "rows": len(rows),
            "timings": timings,
        }
        if log_questions:  # off by default: questions and SQL reveal user data
            outcome.update(question=req.message, sql=final.get("sql", ""))
        request_log.log_event("chat", **outcome)
        return ChatResponse(
            thread_id=thread_id,
            answer=final.get("answer", ""),
            sql=final.get("sql", ""),
            columns=columns,
            rows=rows,
            truncated=final.get("truncated", False),
            failed=final.get("failed", False),
            declined=final.get("declined", False),
            conversions_applied=final.get("conversions_applied", []),
            attempts=final.get("attempts", 0),
            trace=final.get("trace", []),
            timings=timings,
        )

    return app


app = create_app()
