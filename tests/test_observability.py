"""Request IDs, JSON request/chat logs, and per-step timings."""

import json
import logging
import re

import pytest
import yaml
from fastapi.testclient import TestClient

from api import create_app
from tests.conftest import FakeLLM

LOGGER = "text_to_sql"
GOOD_SQL = "SELECT name FROM customers"


@pytest.fixture
def make_client(tmp_path, shop_db):
    def _make(responses, llm=None, **overrides):
        cfg = {
            "default_db": str(shop_db),
            "llm": {"model_name": "x", "model_provider": "groq"},
            "retrieval": {"sample_limit": 0},
            "guardrails": {"max_rows": 100},
            "agent_loop": {"max_attempts": 3},
            "uploads": {"dir": str(tmp_path / "up"), "max_mb": 1},
            "checkpoint_db": str(tmp_path / "ck.db"),
        }
        cfg.update(overrides)
        path = tmp_path / "config.yaml"
        path.write_text(yaml.safe_dump(cfg))
        return TestClient(create_app(str(path), llm=llm or FakeLLM(responses)))

    return _make


def events(caplog, name):
    """JSON log records from our logger with the given event name."""
    out = []
    for rec in caplog.records:
        if rec.name != LOGGER:
            continue
        data = json.loads(rec.getMessage())
        if data.get("event") == name:
            out.append(data)
    return out


# ---- request IDs ----


def test_response_gets_a_generated_request_id(make_client):
    with make_client(["x"]) as c:
        r = c.get("/health")
    assert re.fullmatch(r"[0-9a-f]{32}", r.headers["X-Request-ID"])


def test_each_request_gets_its_own_id(make_client):
    with make_client(["x"]) as c:
        a = c.get("/health").headers["X-Request-ID"]
        b = c.get("/health").headers["X-Request-ID"]
    assert a != b


def test_safe_incoming_request_id_is_kept(make_client):
    with make_client(["x"]) as c:
        r = c.get("/health", headers={"X-Request-ID": "lb-7f3a.9_2"})
    assert r.headers["X-Request-ID"] == "lb-7f3a.9_2"


@pytest.mark.parametrize(
    "unsafe",
    ['a" "event": "forged', "x" * 65, "has space", ""],
)
def test_unsafe_incoming_request_id_is_replaced(make_client, unsafe):
    # Client-controlled text must not be copied into logs unchecked.
    with make_client(["x"]) as c:
        r = c.get("/health", headers={"X-Request-ID": unsafe})
    assert re.fullmatch(r"[0-9a-f]{32}", r.headers["X-Request-ID"])


# ---- request log ----


def test_one_request_log_line_with_status_and_duration(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client(["x"]) as c:
        r = c.post("/chat", json={"message": "hi", "db_id": "missing"})
    assert r.status_code == 404
    [line] = [e for e in events(caplog, "request") if e["path"] == "/chat"]
    assert line["method"] == "POST"
    assert line["status"] == 404
    assert line["request_id"] == r.headers["X-Request-ID"]
    assert isinstance(line["duration_ms"], (int, float)) and line["duration_ms"] >= 0


# ---- step timings ----


def test_chat_returns_step_timings_in_order_including_retries(make_client):
    responses = ["SELECT nope FROM customers", GOOD_SQL, "Ann and Bob."]
    with make_client(responses) as c:
        r = c.post("/chat", json={"message": "names"}).json()
    assert [t["step"] for t in r["timings"]] == [
        "generate_sql",
        "execute_sql",
        "generate_sql",  # retry after the execution error
        "execute_sql",
        "postprocess",
        "summarize",
    ]
    assert all(isinstance(t["ms"], (int, float)) and t["ms"] >= 0 for t in r["timings"])


def test_timings_cover_only_the_current_turn(make_client):
    # State is checkpointed per thread; turn 2 must not carry turn 1's steps.
    with make_client([GOOD_SQL, "Ann and Bob.", GOOD_SQL, "Still Ann and Bob."]) as c:
        first = c.post("/chat", json={"message": "names"}).json()
        second = c.post(
            "/chat", json={"message": "names again", "thread_id": first["thread_id"]}
        ).json()
    assert [t["step"] for t in second["timings"]] == [
        "generate_sql",
        "execute_sql",
        "postprocess",
        "summarize",
    ]


def test_declined_turn_times_generate_and_decline(make_client):
    with make_client(["CANNOT_ANSWER"]) as c:
        r = c.post("/chat", json={"message": "delete everyone"}).json()
    assert [t["step"] for t in r["timings"]] == ["generate_sql", "decline"]


# ---- chat log and privacy ----


def test_chat_log_has_outcome_but_not_question_or_sql_by_default(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client([GOOD_SQL, "Ann and Bob."]) as c:
        r = c.post("/chat", json={"message": "secret salary of Ann"})
    body = r.json()
    [line] = events(caplog, "chat")
    assert line["request_id"] == r.headers["X-Request-ID"]
    assert line["thread_id"] == body["thread_id"]
    assert line["attempts"] == 1
    assert line["failed"] is False and line["declined"] is False
    assert line["rows"] == 2
    assert [t["step"] for t in line["timings"]] == [
        "generate_sql",
        "execute_sql",
        "postprocess",
        "summarize",
    ]
    everything = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "secret salary" not in everything
    assert "FROM customers" not in everything


def test_chat_log_includes_question_and_sql_when_enabled(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client([GOOD_SQL, "Ann and Bob."], logging={"log_questions": True}) as c:
        c.post("/chat", json={"message": "secret salary of Ann"})
    [line] = events(caplog, "chat")
    assert line["question"] == "secret salary of Ann"
    assert line["sql"].startswith(GOOD_SQL)  # guardrails may append a LIMIT


# ---- step and route events (state machine) ----


def flow(caplog):
    """(event, step-or-from, outcome-or-decision) for step/route events, in order."""
    out = []
    for rec in caplog.records:
        if rec.name != LOGGER:
            continue
        e = json.loads(rec.getMessage())
        if e["event"] == "step":
            out.append(("step", e["step"], e["outcome"]))
        elif e["event"] == "route":
            out.append(("route", e["from"], e["decision"]))
    return out


def step_events(caplog, step):
    return [e for e in events(caplog, "step") if e["step"] == step]


def test_retried_question_logs_every_step_and_decision_in_order(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    responses = ["SELECT nope FROM customers", GOOD_SQL, "Ann and Bob."]
    with make_client(responses) as c:
        c.post("/chat", json={"message": "names"})
    assert flow(caplog) == [
        ("step", "generate_sql", "sql_generated"),
        ("route", "generate_sql", "execute_sql"),
        ("step", "execute_sql", "sqlite_error"),
        ("route", "execute_sql", "retry"),
        ("step", "generate_sql", "sql_generated"),
        ("route", "generate_sql", "execute_sql"),
        ("step", "execute_sql", "ok"),
        ("route", "execute_sql", "postprocess"),
        ("step", "postprocess", "nothing_to_convert"),
        ("step", "summarize", "ok"),
    ]


def test_step_events_carry_counts_not_data(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    responses = ["SELECT nope FROM customers", GOOD_SQL, "Ann and Bob."]
    with make_client(responses) as c:
        c.post("/chat", json={"message": "names"})
    gen1, gen2 = step_events(caplog, "generate_sql")
    assert gen1["schema"] == "full"
    assert gen1["tables_shown"] == 2 and gen1["tables_total"] == 2
    assert gen1["is_retry"] is False and gen2["is_retry"] is True
    assert gen1["full_schema_retry"] is False
    bad, ok = step_events(caplog, "execute_sql")
    assert bad["attempt"] == 1 and bad["error_type"] == "DatabaseError"
    assert ok["attempt"] == 2 and ok["rows"] == 2 and ok["truncated"] is False
    retry = [e for e in events(caplog, "route") if e["decision"] == "retry"]
    assert retry[0]["attempt"] == 1 and retry[0]["max_attempts"] == 3
    [summ] = step_events(caplog, "summarize")
    assert summ["history_saved"] is True and summ["row_cap_note"] is False
    assert all(isinstance(e["ms"], (int, float)) for e in events(caplog, "step"))


def test_all_events_of_a_request_share_its_request_id(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client([GOOD_SQL, "Ann and Bob."]) as c:
        r = c.post("/chat", json={"message": "names"})
    rid = r.headers["X-Request-ID"]
    thread = r.json()["thread_id"]
    ours = events(caplog, "step") + events(caplog, "route") + events(caplog, "chat")
    assert len(ours) >= 6
    assert {e["request_id"] for e in ours} == {rid}
    assert {e["thread_id"] for e in ours} == {thread}


def test_guardrail_rejections_end_in_give_up(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client(["DELETE FROM customers"]) as c:
        c.post("/chat", json={"message": "delete everyone"})
    outcomes = [e["outcome"] for e in step_events(caplog, "execute_sql")]
    assert outcomes == ["guardrail_rejected"] * 3
    assert flow(caplog)[-2:] == [
        ("route", "execute_sql", "give_up"),
        ("step", "give_up", "gave_up"),
    ]
    [gave_up] = step_events(caplog, "give_up")
    assert gave_up["attempts"] == 3


def test_empty_result_is_labelled(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    empty = "SELECT name FROM customers WHERE city = 'Atlantis'"
    with make_client([empty, GOOD_SQL, "Ann and Bob."]) as c:
        c.post("/chat", json={"message": "names"})
    outcomes = [e["outcome"] for e in step_events(caplog, "execute_sql")]
    assert outcomes == ["empty_result", "ok"]


def test_query_timeout_is_labelled_separately_from_sql_errors(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    forever = (
        "WITH RECURSIVE c(x) AS (SELECT 1 UNION ALL SELECT x + 1 FROM c) "
        "SELECT count(*) FROM c"
    )
    with make_client(
        [forever, GOOD_SQL, "Ann and Bob."],
        guardrails={"max_rows": 100, "query_timeout_s": 0.2},
    ) as c:
        c.post("/chat", json={"message": "count forever"})
    outcomes = [e["outcome"] for e in step_events(caplog, "execute_sql")]
    assert outcomes == ["timeout", "ok"]


def test_raw_use_of_converted_column_is_labelled(make_client, caplog, priced_db):
    from tests.test_auto_conversions import PP_CFG

    caplog.set_level(logging.INFO, logger=LOGGER)
    fn = "SELECT AVG(convert_currency(price)) AS avg_price FROM bookings"
    with make_client(
        ["SELECT MAX(price) FROM bookings", fn, "ok"],
        default_db=str(priced_db),
        postprocess=PP_CFG,
    ) as c:
        c.post("/chat", json={"message": "max price", "conversions": ["auto"]})
    outcomes = [e["outcome"] for e in step_events(caplog, "execute_sql")]
    assert outcomes == ["raw_converted_column", "ok"]
    [gen1, _] = step_events(caplog, "generate_sql")
    assert gen1["hint_columns"] == 1  # bookings.price


def test_decline_with_full_schema(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client(["CANNOT_ANSWER"]) as c:
        c.post("/chat", json={"message": "delete everyone"})
    assert flow(caplog) == [
        ("step", "generate_sql", "declined"),
        ("route", "generate_sql", "decline"),
        ("step", "decline", "declined"),
    ]
    [gen] = step_events(caplog, "generate_sql")
    assert gen["full_schema_retry"] is False


def test_decline_on_partial_schema_logs_the_full_schema_retry(fk_db, tmp_path, caplog):
    import asyncio

    from src.sql_agent.graph import build_graph
    from src.sql_agent.nodes import AgentNodes
    from src.sql_agent.retriever import SchemaProvider
    from tests.test_retriever import StubRetriever
    from utils.db_registry import DatabaseRegistry

    caplog.set_level(logging.INFO, logger=LOGGER)
    reg = DatabaseRegistry(upload_dir=str(tmp_path / "up"), default_db=str(fk_db))
    prov = SchemaProvider(sample_limit=0, full_schema_max_tables=8, k=5)
    prov._retrievers["default"] = StubRetriever(["filler0"])  # retrieval misses
    graph = build_graph(AgentNodes(FakeLLM(["CANNOT_ANSWER"]), reg, prov, {}))
    asyncio.run(graph.ainvoke({"question": "delete all", "messages": []}))
    [gen] = step_events(caplog, "generate_sql")
    assert gen["outcome"] == "declined_after_full_schema"
    assert gen["schema"] == "partial" and gen["full_schema_retry"] is True
    assert gen["tables_shown"] == 1 and gen["tables_total"] == 12


class BoomLLM:
    async def ainvoke(self, messages):
        raise RuntimeError("model exploded")


def test_node_exception_is_logged_and_request_fails(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client([], llm=BoomLLM()) as c:
        r = c.post("/chat", json={"message": "names"})
    assert r.status_code == 500
    [gen] = step_events(caplog, "generate_sql")
    assert gen["outcome"] == "exception" and gen["error_type"] == "RuntimeError"
    [err] = events(caplog, "error")
    assert err["error_type"] == "RuntimeError"
    assert err["request_id"] == r.headers["X-Request-ID"]


# ---- events outside the graph ----


def test_startup_event_summarises_config(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client(["x"]):
        pass
    [start] = events(caplog, "startup")
    assert start["model"] == "x" and start["provider"] == "groq"
    assert start["max_attempts"] == 3 and start["history_turns"] == 5
    assert start["log_questions"] is False and start["uploads"] == 0


def test_upload_accepted_and_rejected_events(make_client, caplog, shop_db):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client(["x"]) as c:
        ok = c.post("/upload-db", files={"file": ("a.db", shop_db.read_bytes())})
        c.post("/upload-db", files={"file": ("a.txt", b"hello")})
        c.post("/upload-db", files={"file": ("b.db", b"not sqlite at all")})
    accepted, bad_suffix, bad_header = events(caplog, "upload")
    assert accepted["outcome"] == "accepted"
    assert accepted["db_id"] == ok.json()["db_id"]
    assert isinstance(accepted["size_mb"], (int, float))
    assert (bad_suffix["outcome"], bad_suffix["reason"]) == ("rejected", "suffix")
    assert (bad_header["outcome"], bad_header["reason"]) == ("rejected", "header")


def test_expired_uploads_removed_at_startup_are_logged(make_client, caplog, tmp_path):
    import os
    import time

    caplog.set_level(logging.INFO, logger=LOGGER)
    up = tmp_path / "up"
    up.mkdir()
    old = up / "0123456789ab.db"
    old.write_bytes(b"SQLite format 3\x00")
    two_hours_ago = time.time() - 7200
    os.utime(old, (two_hours_ago, two_hours_ago))
    with make_client(["x"], uploads={"dir": str(up), "max_mb": 1, "ttl_hours": 1}):
        pass
    assert not old.exists()
    assert [e["removed"] for e in events(caplog, "cleanup")] == [1]


def test_schema_cache_built_once_per_database(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client([GOOD_SQL, "Ann and Bob."]) as c:
        c.post("/chat", json={"message": "names"})
        c.post("/chat", json={"message": "names again"})
    [cache] = events(caplog, "schema_cache")
    assert cache["tables"] == 2 and cache["mode"] == "full"
    assert isinstance(cache["build_ms"], (int, float))


# ---- privacy across all new events ----


def test_no_user_data_in_any_event_by_default(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    responses = ["SELECT nope FROM customers", GOOD_SQL, "Ann and Bob."]
    with make_client(responses) as c:
        c.post("/chat", json={"message": "secret salary of Ann"})
    everything = "\n".join(r.getMessage() for r in caplog.records if r.name == LOGGER)
    for private in ["secret salary", "FROM customers", "no such column", "Paris"]:
        assert private not in everything, private


def test_error_text_and_sql_appear_only_when_enabled(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    responses = ["SELECT nope FROM customers", GOOD_SQL, "Ann and Bob."]
    with make_client(responses, logging={"log_questions": True}) as c:
        c.post("/chat", json={"message": "names"})
    bad = step_events(caplog, "execute_sql")[0]
    assert "no such column: nope" in bad["error"]
    assert bad["sql"] == "SELECT nope FROM customers"


@pytest.mark.slow
def test_embedding_model_load_is_logged_once(fk_db, caplog):
    from src.sql_agent.retriever import SchemaProvider

    caplog.set_level(logging.INFO, logger=LOGGER)
    prov = SchemaProvider(sample_limit=0, full_schema_max_tables=8, k=5)
    prov.select_tables("db", str(fk_db), "orders per customer")
    prov.select_tables("db", str(fk_db), "products")
    [load] = events(caplog, "embedding_model_load")
    assert load["model"] == "all-MiniLM-L6-v2" and load["ms"] > 0
    [cache] = events(caplog, "schema_cache")
    assert cache["tables"] == 12 and cache["mode"] == "hybrid"


# ---- master switch (logging.enabled / LOGGING_ENABLED) ----


def our_records(caplog):
    return [rec for rec in caplog.records if rec.name == LOGGER]


def test_disabled_logging_emits_nothing_but_keeps_ids_and_timings(
    make_client, caplog, shop_db
):
    caplog.set_level(logging.INFO, logger=LOGGER)
    responses = ["SELECT nope FROM customers", GOOD_SQL, "Ann and Bob."]
    with make_client(responses, logging={"enabled": False}) as c:
        up = c.post("/upload-db", files={"file": ("a.db", shop_db.read_bytes())})
        c.post("/upload-db", files={"file": ("b.db", b"not sqlite at all")})
        r = c.post("/chat", json={"message": "names"})
    assert up.status_code == 200 and r.status_code == 200
    assert our_records(caplog) == []
    # The switch silences logs only: the API response is unchanged.
    assert re.fullmatch(r"[0-9a-f]{32}", r.headers["X-Request-ID"])
    assert [t["step"] for t in r.json()["timings"]][-2:] == ["postprocess", "summarize"]


def test_disabled_logging_skips_failing_node_events(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client([], llm=BoomLLM(), logging={"enabled": False}) as c:
        r = c.post("/chat", json={"message": "names"})
    assert r.status_code == 500
    assert our_records(caplog) == []


def test_env_var_turns_logging_off_over_config(make_client, caplog, monkeypatch):
    monkeypatch.setenv("LOGGING_ENABLED", "false")
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client(["x"], logging={"enabled": True}) as c:
        c.get("/health")
    assert our_records(caplog) == []


def test_env_var_turns_logging_on_over_config(make_client, caplog, monkeypatch):
    monkeypatch.setenv("LOGGING_ENABLED", "true")
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client(["x"], logging={"enabled": False}) as c:
        c.get("/health")
    assert events(caplog, "startup") and events(caplog, "request")


def test_invalid_env_value_fails_startup(make_client, monkeypatch):
    monkeypatch.setenv("LOGGING_ENABLED", "maybe")
    with pytest.raises(ValueError, match="LOGGING_ENABLED"):
        make_client(["x"])


def test_new_app_with_logging_on_logs_again(make_client, caplog):
    caplog.set_level(logging.INFO, logger=LOGGER)
    with make_client(["x"], logging={"enabled": False}) as c:
        c.get("/health")
    assert our_records(caplog) == []
    with make_client(["x"]) as c:  # enabled by default
        c.get("/health")
    assert events(caplog, "startup") and events(caplog, "request")
