"""Offline tests: TestModel (no API key) + InMemoryStore (no Supabase)."""
from pydantic_ai.models.test import TestModel
from support_agent.agent import build_agent
from support_agent.graph import build_graph
from support_agent.store import InMemoryStore


async def test_tools_hit_the_store():
    store = InMemoryStore()
    agent = build_agent(TestModel())  # TestModel calls every tool once
    await agent.run("hi", deps=store)
    assert len(store.tickets) == 1


async def test_graph_saves_memory_per_session():
    store = InMemoryStore()
    app = build_graph(build_agent(TestModel(call_tools=[])), store)
    await app.ainvoke({"session_id": "s1", "user_input": "hello"})
    await app.ainvoke({"session_id": "s1", "user_input": "again"})
    await app.ainvoke({"session_id": "s2", "user_input": "other"})
    assert [m["role"] for m in store.load_messages("s1")] == ["user", "assistant"] * 2
    assert len(store.load_messages("s2")) == 2


def test_lookup_missing_ticket():
    assert InMemoryStore().get_ticket(99) is None


def test_load_messages_limit_zero_returns_nothing():
    store = InMemoryStore()
    store.save_message("s1", "user", "hello")
    assert store.load_messages("s1", limit=0) == []
