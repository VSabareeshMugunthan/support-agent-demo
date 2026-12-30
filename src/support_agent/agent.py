"""PydanticAI agent with two tools. Store is injected via deps."""
from __future__ import annotations

import re
import unicodedata
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any

from pydantic_ai import Agent, RunContext
from pydantic_ai.toolsets import FunctionToolset

from .guard import Decision, GuardedToolset, Rule
from .store import Store

SYSTEM = (
    "You are a customer support agent. Use lookup_ticket to check a ticket by id. "
    "Use create_ticket when the customer reports a new problem and gives an email. "
    "Never invent ticket ids or statuses. If info is missing, ask for it."
)

# Characters Unicode marks as normally invisible, plus the blank braille pattern. Python counts
# some of them as letters. The two joiners and the emoji style marks are left out, because
# some languages and emoji need them.
_INVISIBLE_RE = re.compile(
    "[\u034f\u115f\u1160\u17b4\u17b5\u180b-\u180f\u2065\u2800\u3164\ufe00-\ufe0d\uffa0"
    "\ufff0-\ufff8\U000e0000-\U000e0fff]")

_EMAIL_RE = re.compile(
    r"[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]{1,64}@(?:[A-Za-z0-9-]{1,63}\.)+[A-Za-z]{2,63}",
    re.ASCII,
)


def _check_lookup(args: dict[str, Any]) -> bool:
    if not isinstance(args, dict) or set(args) != {"ticket_id"}:
        return False
    tid = args["ticket_id"]
    return isinstance(tid, int) and not isinstance(tid, bool) and tid >= 1


def _check_create(args: dict[str, Any]) -> bool:
    if not isinstance(args, dict) or set(args) != {"customer_email", "subject"}:
        return False
    email, subject = args["customer_email"], args["subject"]
    if not isinstance(email, str) or len(email) > 254 or not _EMAIL_RE.fullmatch(email):
        return False
    if not isinstance(subject, str) or len(subject) > 200 or not any(c.isalnum() for c in subject):
        return False
    if _INVISIBLE_RE.search(subject):
        return False
    # No control, formatting or text-flipping characters either.
    return all(unicodedata.category(c) not in {"Cc", "Cf", "Cs", "Zl", "Zp"} or c in "\u200c\u200d"
               for c in subject)


# Read-only, so nothing can loosen it while the program runs.
SUPPORT_POLICY: Mapping[str, Rule] = MappingProxyType({
    "lookup_ticket": Rule(max_calls=5, check=_check_lookup),
    "create_ticket": Rule(max_calls=1, check=_check_create),
})


def build_agent(
    model,
    policy: Mapping[str, Rule],
    log: Callable[[Decision], Any] | None = None,
) -> Agent[Store, str]:
    toolset: FunctionToolset[Store] = FunctionToolset()

    @toolset.tool
    def lookup_ticket(ctx: RunContext[Store], ticket_id: int) -> dict:
        """Get a support ticket by its numeric id."""
        return ctx.deps.get_ticket(ticket_id) or {"error": f"ticket {ticket_id} not found"}

    @toolset.tool
    def create_ticket(ctx: RunContext[Store], customer_email: str, subject: str) -> dict:
        """Create a new support ticket. Returns the created ticket."""
        return ctx.deps.create_ticket(customer_email, subject)

    copied = dict(policy)
    unknown = sorted(set(copied) - set(toolset.tools))
    if unknown:
        raise ValueError(f"policy references unknown tool(s): {', '.join(unknown)}")

    guarded = GuardedToolset(toolset, copied, log)
    return Agent(model, deps_type=Store, system_prompt=SYSTEM, toolsets=[guarded])
