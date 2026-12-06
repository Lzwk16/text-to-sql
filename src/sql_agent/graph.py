"""LangGraph assembly for the text-to-SQL agent."""

import time

from langgraph.graph import END, START, StateGraph

from src.sql_agent.nodes import AgentNodes
from src.sql_agent.state import AgentState
from utils import request_log


def _timed(step: str, node):
    """Time each run of ``node``: append {"step", "ms"} to state["timings"] and log
    one ``step`` event with the outcome the node recorded (``ok`` by default)."""

    async def run(state: AgentState) -> dict:
        record = request_log.start_step()
        start = time.perf_counter()
        try:
            update = await node(state)
        except Exception as exc:
            ms = round((time.perf_counter() - start) * 1000, 1)
            record.update(outcome="exception", error_type=type(exc).__name__)
            request_log.log_event("step", step=step, ms=ms, **record)
            raise
        ms = round((time.perf_counter() - start) * 1000, 1)
        request_log.log_event("step", step=step, ms=ms, **record)
        return {
            **update,
            "timings": [*state.get("timings", []), {"step": step, "ms": ms}],
        }

    return run


def build_graph(nodes: AgentNodes, checkpointer=None):
    g = StateGraph(AgentState)
    for step in (
        "generate_sql",
        "execute_sql",
        "postprocess",
        "summarize",
        "give_up",
        "decline",
    ):
        g.add_node(step, _timed(step, getattr(nodes, step)))

    g.add_edge(START, "generate_sql")
    g.add_conditional_edges(
        "generate_sql",
        nodes.route_generate,
        {"execute_sql": "execute_sql", "decline": "decline"},
    )
    g.add_edge("decline", END)
    g.add_conditional_edges(
        "execute_sql",
        nodes.route,
        {"retry": "generate_sql", "postprocess": "postprocess", "give_up": "give_up"},
    )
    g.add_edge("postprocess", "summarize")
    g.add_edge("summarize", END)
    g.add_edge("give_up", END)
    return g.compile(checkpointer=checkpointer)
