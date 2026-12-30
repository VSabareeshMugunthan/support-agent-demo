"""AgentGuard: a tool call runs only if the policy allows it. Enforced in code, not in the prompt."""
from __future__ import annotations

import copy
import json
from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from pydantic_ai.toolsets import AbstractToolset, WrapperToolset

USED = "guard_used"  # run metadata key: pass one Counter to share limits between runs


@dataclass(frozen=True)
class Rule:
    """Allows one tool. `check` gets a copy of the arguments and must return exactly True."""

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
    """What was decided. Holds nothing the model wrote, so it is safe to print or store."""

    tool: str
    allowed: bool
    reason: str


class _Malformed(dict):
    """Arguments that are not a JSON object. Always blocked."""


class _RawArgs:
    """Hands the guard the arguments exactly as the model sent them.

    The library's own validator would first turn "1" and true into 1, and repeats bad values
    in its error. Here it runs last and strictly, once the policy has agreed.
    """

    def __init__(self, validator: Any) -> None:
        self._validator = validator

    def validate_python(self, value: Any, **_: Any) -> dict[str, Any]:
        return value if isinstance(value, dict) else _Malformed()

    def validate_json(self, value: Any, **_: Any) -> dict[str, Any]:
        try:
            return self.validate_python(json.loads(value))
        except ValueError:
            return _Malformed()

    def strict(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._validator.validate_json(json.dumps(args), strict=True)


@dataclass
class GuardedToolset(WrapperToolset[Any]):
    """Wrap a toolset so only policy-approved calls can be seen or executed."""

    policy: Mapping[str, Rule]
    log: Callable[[Decision], Any] | None = None
    _used: Counter = field(default_factory=Counter, repr=False)

    def __post_init__(self) -> None:
        # Copy the policy so mutating the caller's dict later has no effect.
        self.policy = dict(self.policy)
        for name, rule in self.policy.items():
            if not isinstance(rule, Rule):
                raise ValueError(f"policy entry for {name!r} must be a Rule")

    async def for_run(self, ctx: Any) -> GuardedToolset:
        # Limits start fresh for each run, unless the caller shares a counter between runs.
        used = (ctx.metadata or {}).get(USED)
        return GuardedToolset(await self.wrapped.for_run(ctx), self.policy, self.log,
                              Counter() if used is None else used)

    async def for_run_step(self, ctx: Any) -> GuardedToolset:
        # Keep the same counter for every step of a run.
        return GuardedToolset(await self.wrapped.for_run_step(ctx), self.policy, self.log, self._used)

    def visit_and_replace(
        self, visitor: Callable[[AbstractToolset[Any]], AbstractToolset[Any]]
    ) -> GuardedToolset:
        return GuardedToolset(self.wrapped.visit_and_replace(visitor), self.policy, self.log, self._used)

    async def get_tools(self, ctx: Any) -> dict[str, Any]:
        # Default deny: hide tools not explicitly listed in the policy.
        tools = await self.wrapped.get_tools(ctx)
        return {name: replace(tool, args_validator=_RawArgs(tool.args_validator))
                for name, tool in tools.items() if name in self.policy}

    async def call_tool(self, name: str, tool_args: dict[str, Any], ctx: Any, tool: Any) -> Any:
        reason, args = self._decide(name, tool_args, tool)
        # Record before executing, so a call that cannot be recorded does not run. A name that is
        # not in the policy came from the model and could hold any text, so it is not repeated.
        if self.log is not None:
            self.log(Decision(name if name in self.policy else "unlisted tool",
                              reason == "allowed", reason))
        if reason != "allowed":
            return {"error": f"blocked: {reason}"}
        return await self.wrapped.call_tool(name, args, ctx, tool)

    def _decide(self, name: str, tool_args: dict[str, Any], tool: Any) -> tuple[str, dict[str, Any]]:
        """No awaits in here, so calls made at the same time cannot slip past the limit."""
        rule = self.policy.get(name)
        if rule is None:
            return "not in policy", {}
        if self._used[name] >= rule.max_calls:
            return "call limit reached", {}
        try:
            # Exactly True, not merely truthy. The copy stops check() changing the real arguments.
            ok = not isinstance(tool_args, _Malformed) and rule.check(copy.deepcopy(tool_args)) is True
            args = tool.args_validator.strict(tool_args) if ok else {}
        except Exception:  # noqa: BLE001 - any failure while checking blocks the call
            ok = False
        if not ok:
            return "bad arguments", {}
        self._used[name] += 1  # counted before running: a failed call may still have worked
        return "allowed", args
