from unittest.mock import Mock

import pytest
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel

from support_agent.agent import SUPPORT_POLICY, build_agent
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
    assert messages.calls == [
        ("select", "role,content"),
        ("eq", "session_id", "s1"),
        ("order", "created_at", True),
        ("order", "id", True),
        ("limit", 2),
    ]


async def test_lookup_ticket_tool_returns_error_for_missing_id():
    def request_lookup(messages, info):
        if len(messages) == 1:
            return ModelResponse(parts=[ToolCallPart("lookup_ticket", {"ticket_id": 404})])
        return ModelResponse(parts=[TextPart("Done")])

    agent = build_agent(FunctionModel(request_lookup), SUPPORT_POLICY)
    result = await agent.run("Look up ticket 404", deps=InMemoryStore())
    returns = [
        (part.tool_name, part.content)
        for message in result.new_messages()
        for part in message.parts
        if isinstance(part, ToolReturnPart)
    ]
    assert returns == [("lookup_ticket", {"error": "ticket 404 not found"})]


@pytest.mark.parametrize("limit", [0, -1])
def test_in_memory_messages_nonpositive_limit_returns_empty(limit):
    store = InMemoryStore()
    store.save_message("s1", "user", "message")
    assert store.load_messages("s1", limit=limit) == []
