"""AgentGuard: every tool is blocked unless the policy allows that exact call. Offline."""
from contextlib import suppress
from types import SimpleNamespace

import pytest
from pydantic_ai import Agent
from pydantic_ai.exceptions import ModelHTTPError, UnexpectedModelBehavior
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart, ToolReturnPart
from pydantic_ai.models.function import FunctionModel
from pydantic_ai.toolsets import FunctionToolset

from support_agent import cli
from support_agent.agent import SUPPORT_POLICY, build_agent
from support_agent.graph import build_graph
from support_agent.guard import Decision, GuardedToolset, Rule
from support_agent.store import InMemoryStore, WriteTracker

SECRET = "private-argument-text"
TICKET = {"customer_email": "a@example.com", "subject": "Login is broken"}


def always(args):
    return True


def scripted(*steps, seen=None):
    """A model that makes these tool calls, one list per turn, then says "done" and starts over."""
    steps = [*steps, None]
    state = {"next": 0}

    def reply(messages, info):
        if seen is not None:
            seen.append([t.name for t in info.function_tools])
        step = steps[state["next"] % len(steps)]
        state["next"] += 1
        if step is None:
            return ModelResponse(parts=[TextPart("done")])
        return ModelResponse(parts=[ToolCallPart(name, args) for name, args in step])
    return FunctionModel(reply)


def returned(result):
    return [p.content for m in result.new_messages() for p in m.parts if isinstance(p, ToolReturnPart)]


async def run(policy, *steps):
    """Run the support agent once. Returns its store, the tool results and the decisions."""
    store, log = InMemoryStore(), []
    result = await build_agent(scripted(*steps), policy, log.append).run("hi", deps=store)
    return store, returned(result), log


# --- default deny ---------------------------------------------------------------------

async def test_empty_policy_shows_the_model_no_tools():
    seen = []
    await build_agent(scripted(seen=seen), {}).run("hi", deps=InMemoryStore())
    assert seen == [[]]


async def test_model_sees_only_the_allowed_tools():
    seen = []
    policy = {"lookup_ticket": Rule(max_calls=1, check=always)}
    await build_agent(scripted(seen=seen), policy).run("hi", deps=InMemoryStore())
    assert seen == [["lookup_ticket"]]


async def test_hidden_tool_does_not_run_even_if_the_model_calls_it():
    store = InMemoryStore()
    policy = {"lookup_ticket": Rule(max_calls=1, check=always)}
    with suppress(UnexpectedModelBehavior):
        await build_agent(scripted([("create_ticket", TICKET)]), policy).run("hi", deps=store)
    assert store.tickets == {}


async def test_call_is_checked_again_even_if_the_tool_was_not_hidden():
    log = []
    guarded = GuardedToolset(FunctionToolset(), {}, log.append)
    # the name came from the model and could hold any text, so it is not repeated
    assert await guarded.call_tool(SECRET, {}, None, None) == {"error": "blocked: not in policy"}
    assert log == [Decision("unlisted tool", False, "not in policy")]


def test_policy_must_be_given():
    with pytest.raises(TypeError):
        build_agent(scripted())


# --- arguments ------------------------------------------------------------------------

@pytest.mark.parametrize("verdict", [False, None, "yes", 1])
async def test_only_an_exact_true_allows_a_call(verdict):
    policy = {"create_ticket": Rule(max_calls=1, check=lambda args: verdict)}
    store, results, log = await run(policy, [("create_ticket", TICKET)])
    assert store.tickets == {}
    assert results == [{"error": "blocked: bad arguments"}]
    assert log == [Decision("create_ticket", False, "bad arguments")]


async def test_a_check_that_crashes_blocks_the_call():
    def crash(args):
        raise RuntimeError(SECRET)
    store, results, log = await run(
        {"create_ticket": Rule(max_calls=1, check=crash)}, [("create_ticket", TICKET)])
    assert store.tickets == {}
    assert results == [{"error": "blocked: bad arguments"}]
    assert log == [Decision("create_ticket", False, "bad arguments")]


async def test_the_check_gets_the_real_arguments_but_cannot_change_them():
    seen = []

    def meddle(args):
        seen.append(dict(args))
        args["subject"] = "changed"
        return True
    store, _, _ = await run(
        {"create_ticket": Rule(max_calls=1, check=meddle)}, [("create_ticket", TICKET)])
    assert seen == [TICKET]
    assert store.tickets[1]["subject"] == TICKET["subject"]


@pytest.mark.parametrize("args", [
    {**TICKET, "subject": 7}, {**TICKET, "extra": SECRET}, {"subject": SECRET}, "not json", '["a"]'])
async def test_wrong_types_are_blocked_even_if_the_check_agrees(args):
    store, results, _ = await run({"create_ticket": Rule(max_calls=1, check=always)}, [("create_ticket", args)])
    assert store.tickets == {}
    assert results == [{"error": "blocked: bad arguments"}]


@pytest.mark.parametrize("ticket_id", ["1", True, 1.0])
async def test_values_are_not_converted_to_fit_even_if_the_check_agrees(ticket_id):
    _, results, _ = await run(
        {"lookup_ticket": Rule(max_calls=1, check=always)}, [("lookup_ticket", {"ticket_id": ticket_id})])
    assert results == [{"error": "blocked: bad arguments"}]


@pytest.mark.parametrize("args", ["not json", "[1]", "null", '"text"'])
async def test_arguments_that_are_not_an_object_never_reach_the_check_or_the_tool(args):
    ran, checked = [], []

    def ping():
        ran.append(1)

    def check(args):
        checked.append(args)
        return True
    guarded = GuardedToolset(FunctionToolset([ping]), {"ping": Rule(max_calls=1, check=check)})
    result = await Agent(scripted([("ping", args)]), toolsets=[guarded]).run("hi")
    assert returned(result) == [{"error": "blocked: bad arguments"}]
    assert ran == [] and checked == []


@pytest.mark.parametrize("args", [
    {"customer_email": SECRET, "subject": [SECRET]}, {SECRET: SECRET}, "{" + SECRET])
async def test_blocked_arguments_are_never_repeated(args):
    result = await build_agent(scripted([("create_ticket", args)]), SUPPORT_POLICY).run(
        "hi", deps=InMemoryStore())
    replies = [p for m in result.new_messages() if m.kind == "request" for p in m.parts]
    assert SECRET not in repr(replies)


# --- call limits ----------------------------------------------------------------------

async def test_limit_holds_when_the_model_makes_all_calls_at_once():
    policy = {"create_ticket": Rule(max_calls=2, check=always)}
    store, results, log = await run(policy, [("create_ticket", TICKET)] * 5)
    assert len(store.tickets) == 2
    assert results.count({"error": "blocked: call limit reached"}) == 3
    assert [d.allowed for d in log].count(True) == 2


async def test_limit_holds_across_steps_of_one_run():
    policy = {"create_ticket": Rule(max_calls=1, check=always)}
    store, _, log = await run(policy, [("create_ticket", TICKET)], [("create_ticket", TICKET)])
    assert len(store.tickets) == 1
    assert log == [Decision("create_ticket", True, "allowed"),
                   Decision("create_ticket", False, "call limit reached")]


async def test_each_run_starts_with_a_fresh_limit():
    store = InMemoryStore()
    agent = build_agent(scripted([("create_ticket", TICKET)]),
                        {"create_ticket": Rule(max_calls=1, check=always)})
    await agent.run("hi", deps=store)
    await agent.run("hi", deps=store)
    assert len(store.tickets) == 2


async def test_a_retried_message_keeps_its_limit_and_the_next_message_gets_a_new_one(monkeypatch):
    lookups, fail = [], [True, True, False, False]

    class CountingStore(InMemoryStore):
        def get_ticket(self, ticket_id):
            lookups.append(ticket_id)

    def reply(messages, info):
        if len(messages) == 1:  # first ask for 3 lookups, then fail or finish
            return ModelResponse(parts=[ToolCallPart("lookup_ticket", {"ticket_id": 1}) for _ in range(3)])
        if fail.pop(0):
            raise ModelHTTPError(503, "fake-model")
        return ModelResponse(parts=[TextPart("done")])

    monkeypatch.setattr(cli, "RETRY_DELAYS", (0, 0))
    writes = WriteTracker(CountingStore())
    app = build_graph(build_agent(FunctionModel(reply), SUPPORT_POLICY), writes)
    state = {"session_id": "s", "user_input": "hi"}
    assert await cli.get_reply(app, state, writes) == "done"
    assert len(lookups) == 5  # 3 attempts asked for 9
    assert await cli.get_reply(app, state, writes) == "done"
    assert len(lookups) == 5 + 3


async def test_each_tool_has_its_own_limit():
    policy = {name: Rule(max_calls=1, check=always) for name in ("create_ticket", "lookup_ticket")}
    _, _, log = await run(policy, [("create_ticket", TICKET)], [("lookup_ticket", {"ticket_id": 1})])
    assert [d.allowed for d in log] == [True, True]


async def test_a_blocked_call_does_not_use_up_the_limit():
    policy = {"create_ticket": Rule(max_calls=1, check=lambda args: args["subject"] == "good")}
    store, _, _ = await run(policy, [("create_ticket", TICKET)],
                            [("create_ticket", {**TICKET, "subject": "good"})])
    assert [t["subject"] for t in store.tickets.values()] == ["good"]


async def test_a_call_that_fails_still_counts():
    calls = []

    async def flaky(*_):
        calls.append(1)
        raise RuntimeError("may have worked anyway")
    guarded = GuardedToolset(SimpleNamespace(call_tool=flaky), {"flaky": Rule(max_calls=1, check=always)})
    tool = SimpleNamespace(args_validator=SimpleNamespace(strict=dict))
    with pytest.raises(RuntimeError):
        await guarded.call_tool("flaky", {}, None, tool)
    assert await guarded.call_tool("flaky", {}, None, tool) == {"error": "blocked: call limit reached"}
    assert calls == [1]


# --- record of decisions --------------------------------------------------------------

async def test_record_never_holds_the_arguments():
    policy = {"create_ticket": Rule(max_calls=1, check=always),
              "lookup_ticket": Rule(max_calls=1, check=lambda args: False)}
    _, _, log = await run(policy, [("create_ticket", {**TICKET, "subject": SECRET})],
                          [("create_ticket", {**TICKET, "subject": SECRET})],
                          [("lookup_ticket", {"ticket_id": 987654})])
    assert len(log) == 3
    assert SECRET not in repr(log) and "987654" not in repr(log)


async def test_a_call_that_cannot_be_recorded_does_not_run():
    def broken(decision):
        raise OSError("disk full")
    store = InMemoryStore()
    agent = build_agent(scripted([("create_ticket", TICKET)]),
                        {"create_ticket": Rule(max_calls=1, check=always)}, broken)
    with pytest.raises(OSError):
        await agent.run("hi", deps=store)
    assert store.tickets == {}


# --- mistakes in the policy itself ----------------------------------------------------

@pytest.mark.parametrize("max_calls", [0, -1, True, 1.5, "1", None])
def test_bad_limit_is_refused(max_calls):
    with pytest.raises(ValueError):
        Rule(max_calls=max_calls, check=always)


def test_check_must_be_a_function():
    with pytest.raises(ValueError):
        Rule(max_calls=1, check=True)


def test_rule_cannot_be_changed_later():
    with pytest.raises(AttributeError):
        Rule(max_calls=1, check=always).max_calls = 99


def test_policy_for_a_tool_that_does_not_exist_is_refused():
    with pytest.raises(ValueError, match="creat_ticket"):
        build_agent(scripted(), {"creat_ticket": Rule(max_calls=1, check=always)})


@pytest.mark.parametrize("rule", [True, None, "allow", 1])
def test_policy_entry_must_be_a_rule(rule):
    with pytest.raises(ValueError):
        build_agent(scripted(), {"lookup_ticket": rule})


async def test_changing_the_policy_after_building_has_no_effect():
    seen, policy = [], {}
    agent = build_agent(scripted(seen=seen), policy)
    policy["create_ticket"] = Rule(max_calls=1, check=always)
    await agent.run("hi", deps=InMemoryStore())
    assert seen == [[]]


async def test_the_guard_keeps_its_own_copy_of_the_policy():
    policy = {}
    guarded = GuardedToolset(SimpleNamespace(call_tool=ran), policy)
    policy["create_ticket"] = Rule(max_calls=1, check=always)
    assert await guarded.call_tool("create_ticket", {}, None, None) == {"error": "blocked: not in policy"}


# --- the real policy ------------------------------------------------------------------

def test_support_policy_covers_exactly_the_two_tools():
    assert {name: rule.max_calls for name, rule in SUPPORT_POLICY.items()} == {
        "lookup_ticket": 5, "create_ticket": 1}


async def allowed_by_support_policy(tool, args):
    """Send the call through the whole agent, so the library handles the arguments first."""
    _, results, log = await run(SUPPORT_POLICY, [(tool, args)])
    (decision,), (result,) = log, results
    assert decision.allowed or result == {"error": f"blocked: {decision.reason}"}
    return decision.allowed


@pytest.mark.parametrize("args, allowed", [
    ({"ticket_id": 1}, True),
    ('{"ticket_id": 1}', True),
    ({"ticket_id": 0}, False),
    ({"ticket_id": -1}, False),
    ({"ticket_id": True}, False),
    ({"ticket_id": "1"}, False),
    ({"ticket_id": 1.0}, False),
    ('{"ticket_id": "1"}', False),
    ('{"ticket_id": 1', False),
    ("[1]", False),
    ({}, False),
    ({"ticket_id": 1, "extra": 1}, False),
])
async def test_support_policy_lookup(args, allowed):
    assert await allowed_by_support_policy("lookup_ticket", args) is allowed


@pytest.mark.parametrize("tool, args", [("create_ticket", TICKET), ("lookup_ticket", {"ticket_id": 1})])
def test_support_policy_refuses_unknown_and_missing_fields_by_itself(tool, args):
    check = SUPPORT_POLICY[tool].check
    assert check(args) is True
    assert check({**args, "extra": 1}) is False
    assert check({}) is False


def test_support_policy_cannot_be_loosened_while_running():
    with pytest.raises(TypeError):
        SUPPORT_POLICY["create_ticket"] = Rule(max_calls=99, check=always)


async def ran(*_):
    return "ran"


@pytest.mark.parametrize("change, allowed", [
    ({}, True),
    ({"subject": "x" * 200}, True),
    ({"subject": "x" * 201}, False),
    ({"subject": "   "}, False),
    ({"subject": "line\nbreak"}, False),
    ({"subject": "\x1b[31mred"}, False),
    ({"subject": "next\u0085line"}, False),
    ({"subject": "next\u2028line"}, False),
    ({"subject": "flipped \u202etxt"}, False),
    ({"subject": "hidden\u200b space"}, False),
    ({"subject": "hidden \U000e0041 tag"}, False),
    ({"subject": "\u200d"}, False),
    ({"subject": "\u3164"}, False),
    ({"subject": "\u115f\u1160"}, False),
    ({"subject": "\uffa0"}, False),
    ({"subject": "blank \u2800"}, False),
    ({"subject": "hidden\ufe01 mark"}, False),
    ({"subject": "hidden\U000e0101 mark"}, False),
    ({"subject": "Heart \u2764\ufe0f"}, True),
    ({"subject": "\u0b89\u0bb3\u0bcd\u0ba8\u0bc1\u0bb4\u0bc8\u0bb5\u0bc1 \u0baa\u0bbf\u0bb4\u0bc8"}, True),
    ({"subject": "\u0646\u0645\u06cc\u200c\u0634\u0648\u062f"}, True),
    ({"subject": "Help \U0001f468\u200d\U0001f4bb"}, True),
    ({"subject": None}, False),
    ({"customer_email": "not-an-email"}, False),
    ({"customer_email": "a@b"}, False),
    ({"customer_email": "a@example.com\n"}, False),
    ({"customer_email": "a@example.com, b@example.com"}, False),
    ({"customer_email": "a@b@example.com"}, False),
    ({"customer_email": "a" * 250 + "@example.com"}, False),
    ({"customer_email": "a@" + "b.b" * 90 + ".com"}, False),
    ({"customer_email": None}, False),
    ({"extra": "x"}, False),
])
async def test_support_policy_create(change, allowed):
    assert await allowed_by_support_policy("create_ticket", {**TICKET, **change}) is allowed


async def test_command_line_uses_the_real_policy_and_shows_only_blocked_calls(monkeypatch, capsys):
    built = []

    def build(model, policy, log):
        built.append((policy, log))
        return Agent(scripted())

    def no_input(_):
        raise EOFError
    monkeypatch.setattr(cli, "load_dotenv", lambda: None)
    monkeypatch.setattr(cli, "load_config", lambda: {
        "model": "m", "supabase_url": "u", "supabase_key": "k"})
    monkeypatch.setattr(cli, "SupabaseStore", lambda url, key: InMemoryStore())
    monkeypatch.setattr(cli, "build_agent", build)
    monkeypatch.setattr("builtins.input", no_input)
    await cli.main()
    (policy, log), = built
    assert policy is SUPPORT_POLICY
    capsys.readouterr()
    log(Decision("lookup_ticket", True, "allowed"))
    log(Decision("create_ticket", False, "call limit reached"))
    assert capsys.readouterr().out == "[guard] create_ticket blocked: call limit reached\n"
