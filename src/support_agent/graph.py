"""LangGraph flow: load_memory -> run_agent -> save_memory."""
from __future__ import annotations
from collections import Counter
from typing import TypedDict
from langgraph.graph import StateGraph, START, END
from .guard import USED
from .store import Store


class State(TypedDict, total=False):
    session_id: str
    user_input: str
    history: list[dict]
    used: Counter  # tool calls so far for this message, kept when the message is retried
    reply: str


def build_graph(agent, store: Store):
    def load_memory(s: State) -> State:
        return {"history": store.load_messages(s["session_id"])}

    async def run_agent(s: State) -> State:
        past = "\n".join(f"{m['role']}: {m['content']}" for m in s.get("history", []))
        prompt = f"Conversation so far:\n{past}\n\nuser: {s['user_input']}" if past else s["user_input"]
        result = await agent.run(prompt, deps=store, metadata={USED: s.get("used")})
        return {"reply": result.output}

    def save_memory(s: State) -> State:
        store.save_message(s["session_id"], "user", s["user_input"])
        store.save_message(s["session_id"], "assistant", s["reply"])
        return {}

    g = StateGraph(State)
    g.add_node("load_memory", load_memory)
    g.add_node("run_agent", run_agent)
    g.add_node("save_memory", save_memory)
    g.add_edge(START, "load_memory")
    g.add_edge("load_memory", "run_agent")
    g.add_edge("run_agent", "save_memory")
    g.add_edge("save_memory", END)
    return g.compile()
