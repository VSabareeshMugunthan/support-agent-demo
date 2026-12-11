"""PydanticAI agent with two tools. Store is injected via deps."""
from __future__ import annotations
from pydantic_ai import Agent, RunContext
from .store import Store

SYSTEM = (
    "You are a customer support agent. Use lookup_ticket to check a ticket by id. "
    "Use create_ticket when the customer reports a new problem and gives an email. "
    "Never invent ticket ids or statuses. If info is missing, ask for it."
)


def build_agent(model) -> Agent[Store, str]:
    agent = Agent(model, deps_type=Store, system_prompt=SYSTEM)

    @agent.tool
    def lookup_ticket(ctx: RunContext[Store], ticket_id: int) -> dict:
        """Get a support ticket by its numeric id."""
        return ctx.deps.get_ticket(ticket_id) or {"error": f"ticket {ticket_id} not found"}

    @agent.tool
    def create_ticket(ctx: RunContext[Store], customer_email: str, subject: str) -> dict:
        """Create a new support ticket. Returns the created ticket."""
        return ctx.deps.create_ticket(customer_email, subject)

    return agent
