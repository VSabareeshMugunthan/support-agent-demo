from unittest.mock import Mock

import pytest

from support_agent.agent import build_agent
from support_agent.store import InMemoryStore, SupabaseStore


class FakeQuery:
    def __init__(self, rows):
        self.rows = rows
        self.calls = []

    def select(self, columns):
        self.calls.append(("select", columns))
        return self

    def eq(self, column, value):
        self.calls.append(("eq", column, value))
        return self

    def order(self, column, desc=False):
        self.calls.append(("order", column, desc))
        return self

    def limit(self, count):
        self.calls.append(("limit", count))
        return self

    def insert(self, values):
        self.calls.append(("insert", values))
        return self

    def execute(self):
        return Mock(data=self.rows)


class FakeClient:
    def __init__(self, tables):
        self.tables = tables

    def table(self, name):
        return self.tables[name]


@pytest.fixture
def fake_supabase(monkeypatch):
    import supabase

    messages = FakeQuery([
        {"role": "assistant", "content": "new"},
        {"role": "user", "content": "old"},
    ])
    tickets = FakeQuery([{"id": 7, "subject": "refund"}])
    client = FakeClient({"tickets": tickets, "messages": messages})
    create_client = Mock(return_value=client)
    monkeypatch.setattr(supabase, "create_client", create_client)
    return create_client, tickets, messages


def test_supabase_ticket_lookup_found_and_missing(fake_supabase):
    create_client, tickets, _ = fake_supabase
    store = SupabaseStore("https://example.supabase.co", "placeholder")
    assert create_client.call_count == 1
    assert store.get_ticket(7) == {"id": 7, "subject": "refund"}
    tickets.rows = []
    assert store.get_ticket(99) is None
    assert ("eq", "id", 99) in tickets.calls


def test_supabase_create_ticket_returns_inserted_row(fake_supabase):
    _, tickets, _ = fake_supabase
    tickets.rows = [{"id": 8, "customer_email": "a@example.com", "subject": "help"}]
    store = SupabaseStore("https://example.supabase.co", "placeholder")
    row = store.create_ticket("a@example.com", "help")
    assert row == tickets.rows[0]
    assert ("insert", {"customer_email": "a@example.com", "subject": "help"}) in tickets.calls


def test_supabase_messages_are_oldest_first_limited_and_ordered(fake_supabase):
    _, _, messages = fake_supabase
    store = SupabaseStore("https://example.supabase.co", "placeholder")
    assert store.load_messages("s1", limit=2) == [
        {"role": "user", "content": "old"},
        {"role": "assistant", "content": "new"},
    ]
    assert ("order", "created_at", True) in messages.calls
    assert ("order", "id", True) in messages.calls
    assert messages.calls[-1] == ("limit", 2)


def test_lookup_ticket_tool_returns_error_for_missing_id():
    agent = build_agent("test")
    tool = agent._function_toolset.tools["lookup_ticket"]
    result = tool.function(Mock(deps=InMemoryStore()), 404)
    assert result == {"error": "ticket 404 not found"}


@pytest.mark.parametrize("limit", [0, -1])
def test_in_memory_messages_nonpositive_limit_returns_empty(limit):
    store = InMemoryStore()
    store.save_message("s1", "user", "message")
    assert store.load_messages("s1", limit=limit) == []
