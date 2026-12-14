"""Data access. SupabaseStore for real runs, InMemoryStore for tests."""
from __future__ import annotations
from typing import Protocol


class Store(Protocol):
    def get_ticket(self, ticket_id: int) -> dict | None: ...
    def create_ticket(self, customer_email: str, subject: str) -> dict: ...
    def load_messages(self, session_id: str, limit: int = 20) -> list[dict]: ...
    def save_message(self, session_id: str, role: str, content: str) -> None: ...


class SupabaseStore:
    def __init__(self, url: str, key: str):
        from supabase import create_client
        self.db = create_client(url, key)

    def get_ticket(self, ticket_id):
        rows = self.db.table("tickets").select("*").eq("id", ticket_id).limit(1).execute().data
        return rows[0] if rows else None

    def create_ticket(self, customer_email, subject):
        return self.db.table("tickets").insert(
            {"customer_email": customer_email, "subject": subject}
        ).execute().data[0]

    def load_messages(self, session_id, limit=20):
        rows = (self.db.table("messages").select("role,content")
                .eq("session_id", session_id).order("created_at", desc=True)
                .order("id", desc=True)  # tie-break for equal timestamps
                .limit(limit).execute().data)
        return list(reversed(rows))

    def save_message(self, session_id, role, content):
        self.db.table("messages").insert(
            {"session_id": session_id, "role": role, "content": content}
        ).execute()


class InMemoryStore:
    def __init__(self):
        self.tickets: dict[int, dict] = {}
        self.messages: list[dict] = []

    def get_ticket(self, ticket_id):
        return self.tickets.get(ticket_id)

    def create_ticket(self, customer_email, subject):
        tid = len(self.tickets) + 1
        t = {"id": tid, "customer_email": customer_email, "subject": subject, "status": "open"}
        self.tickets[tid] = t
        return t

    def load_messages(self, session_id, limit=20):
        if limit <= 0:  # [-0:] would return everything
            return []
        return [m for m in self.messages if m["session_id"] == session_id][-limit:]

    def save_message(self, session_id, role, content):
        self.messages.append({"session_id": session_id, "role": role, "content": content})
