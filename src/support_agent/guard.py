"""AgentGuard: default-deny tool wrapper enforcing per-run limits and argument checks."""
from __future__ import annotations

import copy
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from pydantic_ai.toolsets import AbstractToolset, WrapperToolset


@dataclass(frozen=True)
class Rule:
    """Immutable allow-rule for a single tool."""

    max_calls: int
    check: Callable[[dict[str, Any]], bool]

    def __post_init__(self) -> None:
        # Reject bool because isinstance(True, int) is True in Python.
        if isinstance(self.max_calls, bool) or not isinstance(self.max_calls, int) or self.max_calls < 1:
            raise ValueError("max_calls must be a positive int")
        if not callable(self.check):
            raise ValueError("check must be callable")


@dataclass(frozen=True)
class Decision:
    """Audit record for one tool call decision. Never contains tool arguments."""

    tool: str
    allowed: bool
    reason: str


@dataclass
class GuardedToolset(WrapperToolset[Any]):
    """Wrap a toolset so only policy-approved calls can be seen or executed."""

    policy: Mapping[str, Rule]
    log: Callable[[Decision], Any] | None = None
    _counts: dict[str, int] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        # Copy the policy so mutating the caller's dict later has no effect.
        copied = dict(self.policy)
        for name, rule in copied.items():
            if not isinstance(rule, Rule):
                raise ValueError(f"policy entry for {name!r} must be a Rule")
        self.policy = copied

    def _record(self, tool: str, allowed: bool, reason: str) -> dict[str, str] | None:
        # Record before executing so a logging failure blocks the tool call.
        if self.log is not None:
            self.log(Decision(tool, allowed, reason))
        return None if allowed else {"error": f"blocked: {reason}"}

    async def for_run(self, ctx: Any) -> GuardedToolset:
        # Fresh counter dict per run so call limits do not leak across runs.
        return GuardedToolset(await self.wrapped.for_run(ctx), self.policy, self.log)

    async def for_run_step(self, ctx: Any) -> GuardedToolset:
        new_wrapped = await self.wrapped.for_run_step(ctx)
        if new_wrapped is self.wrapped:
            return self
        # Keep the shared _counts across steps within a single run.
        return GuardedToolset(new_wrapped, self.policy, self.log, self._counts)

    def visit_and_replace(
        self, visitor: Callable[[AbstractToolset[Any]], AbstractToolset[Any]]
    ) -> GuardedToolset:
        return GuardedToolset(self.wrapped.visit_and_replace(visitor), self.policy, self.log, self._counts)

    async def get_tools(self, ctx: Any) -> dict[str, Any]:
        # Default deny: hide tools not explicitly listed in the policy.
        tools = await self.wrapped.get_tools(ctx)
        return {name: tool for name, tool in tools.items() if name in self.policy}

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: Any, tool: Any) -> Any:
        rule = self.policy.get(name)
        if rule is None:
            return self._record(name, False, "not in policy")
        count = self._counts.get(name, 0)
        if count >= rule.max_calls:
            return self._record(name, False, "call limit reached")
        # Pass a deep copy so check() cannot mutate the real tool arguments.
        try:
            verdict = rule.check(copy.deepcopy(tool_args))
        except Exception:  # noqa: BLE001 - any check failure blocks the call
            verdict = False
        # Require exact True, not merely a truthy value.
        if verdict is not True:
            return self._record(name, False, "bad arguments")
        self._record(name, True, "allowed")
        # Count before awaiting so failed or concurrent calls still consume the limit.
        self._counts[name] = count + 1
        return await self.wrapped.call_tool(name, tool_args, ctx, tool)
