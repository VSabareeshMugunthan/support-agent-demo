"""Offline CLI tests: fake app or real graph with a scripted model, no network, no real sleeping."""
from unittest.mock import AsyncMock
import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelResponse, TextPart, ToolCallPart
from pydantic_ai.models.function import FunctionModel
from support_agent import cli
from support_agent.agent import SUPPORT_POLICY, build_agent
from support_agent.graph import build_graph
from support_agent.store import InMemoryStore, WriteTracker

STATE = {"session_id": "s1", "user_input": "hi"}


@pytest.fixture
def sleep(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(cli.asyncio, "sleep", sleep)
    return sleep


def tracker():
    return WriteTracker(InMemoryStore())


def scripted_app(steps, store=None):
    """Real graph + agent; each model request takes the next step: an exception to raise,
    a dict to call create_ticket with, or a string to reply with."""
    store = store or InMemoryStore()
    writes = WriteTracker(store)
    steps = iter(steps)

    def model(messages, info):
        step = next(steps)
        if isinstance(step, Exception):
            raise step
        if isinstance(step, dict):
            return ModelResponse(parts=[ToolCallPart("create_ticket", step)])
        return ModelResponse(parts=[TextPart(step)])

    return build_graph(build_agent(FunctionModel(model), SUPPORT_POLICY), writes), writes, store


NEW_TICKET = {"customer_email": "a@example.com", "subject": "broken"}


# --- existing retry policy (no write attempted) ---------------------------------------

async def test_get_reply_retries_after_503(sleep):
    error = ModelHTTPError(503, "fake-model")
    app = AsyncMock()
    app.ainvoke.side_effect = [error, error, {"reply": "hello"}]

    assert await cli.get_reply(app, STATE, tracker()) == "hello"
    assert app.ainvoke.await_count == 3
    assert [c.args for c in sleep.await_args_list] == [(2,), (4,)]


async def test_get_reply_gives_up_after_three_503s(sleep, capsys):
    app = AsyncMock()
    app.ainvoke.side_effect = ModelHTTPError(503, "fake-model")

    assert await cli.get_reply(app, STATE, tracker()) is None
    assert capsys.readouterr().out == "[model unavailable (503), try again in a minute]\n"
    assert app.ainvoke.await_count == 3
    assert [c.args for c in sleep.await_args_list] == [(2,), (4,)]


async def test_get_reply_does_not_retry_401(sleep, capsys):
    app = AsyncMock()
    app.ainvoke.side_effect = ModelHTTPError(401, "fake-model")

    assert await cli.get_reply(app, STATE, tracker()) is None
    assert capsys.readouterr().out == "[model unavailable (401), try again in a minute]\n"
    assert app.ainvoke.await_count == 1
    sleep.assert_not_awaited()


async def test_get_reply_reports_non_http_error_without_retry(sleep, capsys):
    app = AsyncMock()
    app.ainvoke.side_effect = TimeoutError("slow")

    assert await cli.get_reply(app, STATE, tracker()) is None
    assert capsys.readouterr().out == "[agent error: TimeoutError, try again]\n"
    assert app.ainvoke.await_count == 1
    sleep.assert_not_awaited()


async def test_get_reply_works_again_after_error(sleep):
    app = AsyncMock()
    app.ainvoke.side_effect = [TimeoutError("slow"), {"reply": "hello"}]
    writes = tracker()

    assert await cli.get_reply(app, STATE, writes) is None
    assert await cli.get_reply(app, STATE, writes) == "hello"


# --- retry safety on the real graph -----------------------------------------------------

async def test_503_before_any_write_is_retried(sleep):  # 1
    app, writes, store = scripted_app([ModelHTTPError(503, "m"), "hello"])

    assert await cli.get_reply(app, STATE, writes) == "hello"
    assert [c.args for c in sleep.await_args_list] == [(2,)]
    assert [m["role"] for m in store.messages] == ["user", "assistant"]  # saved once


async def test_503_after_ticket_created_is_not_retried(sleep, capsys):  # 2
    app, writes, store = scripted_app([NEW_TICKET, ModelHTTPError(503, "m"), "unused"])

    assert await cli.get_reply(app, STATE, writes) is None
    assert capsys.readouterr().out == cli.PARTIAL + "\n"
    assert len(store.tickets) == 1  # no duplicate ticket
    sleep.assert_not_awaited()


class FailingStore(InMemoryStore):
    def __init__(self, fail_on, error, after=0):
        super().__init__()
        self.fail_on, self.error, self.after, self.calls = fail_on, error, after, 0

    def _maybe_fail(self, name):
        if name == self.fail_on:
            self.calls += 1
            if self.calls > self.after:
                raise self.error

    def create_ticket(self, customer_email, subject):
        self._maybe_fail("create_ticket")
        return super().create_ticket(customer_email, subject)

    def save_message(self, session_id, role, content):
        self._maybe_fail("save_message")
        return super().save_message(session_id, role, content)


@pytest.mark.parametrize("error", [TimeoutError("write timed out"), ModelHTTPError(503, "m")])
async def test_exception_during_write_is_not_retried(sleep, capsys, error):  # 3
    store = FailingStore("create_ticket", error)
    app, writes, _ = scripted_app([NEW_TICKET, "unused"], store)

    assert await cli.get_reply(app, STATE, writes) is None
    assert capsys.readouterr().out == cli.PARTIAL + "\n"
    sleep.assert_not_awaited()


async def test_failure_after_save_message_attempt_is_not_retried(sleep, capsys):  # 4
    # first save_message (user turn) succeeds, second (assistant reply) fails
    store = FailingStore("save_message", ModelHTTPError(503, "m"), after=1)
    app, writes, _ = scripted_app(["hello", "unused"], store)

    assert await cli.get_reply(app, STATE, writes) is None
    assert capsys.readouterr().out == cli.PARTIAL + "\n"
    assert [m["role"] for m in store.messages] == ["user"]  # not saved twice
    sleep.assert_not_awaited()


async def test_next_independent_turn_works_and_retries_again(sleep, capsys):  # 5
    app, writes, store = scripted_app(
        [NEW_TICKET, ModelHTTPError(503, "m"),   # turn 1: partial failure
         ModelHTTPError(503, "m"), "hello"])     # turn 2: 503 before any write

    assert await cli.get_reply(app, STATE, writes) is None
    assert await cli.get_reply(app, {"session_id": "s1", "user_input": "status?"}, writes) == "hello"
    assert capsys.readouterr().out == cli.PARTIAL + "\n"
    assert [c.args for c in sleep.await_args_list] == [(2,)]  # turn 2 was retried
    assert len(store.tickets) == 1


def test_tracker_marks_write_before_delegating():
    writes = WriteTracker(FailingStore("save_message", RuntimeError("boom")))
    writes.get_ticket(1)
    writes.load_messages("s1")
    assert writes.write_attempted is False
    with pytest.raises(RuntimeError):
        writes.save_message("s1", "user", "hi")
    assert writes.write_attempted is True


# --- configuration -----------------------------------------------------------------------

GOOD_ENV = {"MODEL": cli.SUPPORTED_MODEL, "SUPABASE_URL": "https://x.supabase.co",
            "SUPABASE_SECRET_KEY": "fake-secret-value", "GOOGLE_API_KEY": "fake-google-value"}


def test_valid_config_loads():
    assert cli.load_config(GOOD_ENV)["model"] == cli.SUPPORTED_MODEL


@pytest.mark.parametrize("name", ["MODEL", "SUPABASE_URL", "SUPABASE_SECRET_KEY", "GOOGLE_API_KEY"])
@pytest.mark.parametrize("value", [None, "", "   "])
def test_missing_or_empty_config_is_actionable(name, value):  # 6
    env = dict(GOOD_ENV)
    if value is None:
        del env[name]
    else:
        env[name] = value
    with pytest.raises(cli.ConfigError) as exc:
        cli.load_config(env)
    msg = str(exc.value)
    assert f"{name} is missing or empty" in msg and "set it in .env" in msg
    assert "fake-secret-value" not in msg and "fake-google-value" not in msg


@pytest.mark.parametrize("model", ["openai:gpt-4o-mini", "google-gla:gemini-3.5-flash-lite",
                                   "gemini-3.5-flash-lite"])
def test_unsupported_provider_is_rejected_without_fallback(model):
    with pytest.raises(cli.ConfigError) as exc:
        cli.load_config({**GOOD_ENV, "MODEL": model})
    msg = str(exc.value)
    assert "MODEL uses an unsupported provider" in msg
    assert f"set MODEL={cli.SUPPORTED_MODEL}" in msg


def test_gemini_api_key_is_accepted_as_fallback():
    env = {**GOOD_ENV, "GEMINI_API_KEY": "fake-gemini-value"}
    del env["GOOGLE_API_KEY"]
    assert cli.load_config(env)["model"] == cli.SUPPORTED_MODEL


@pytest.mark.parametrize("model", ["google:", "google:   ", "google: \t"])
def test_empty_model_name_after_provider_is_rejected(model):
    with pytest.raises(cli.ConfigError) as exc:
        cli.load_config({**GOOD_ENV, "MODEL": model})
    assert f"set MODEL={cli.SUPPORTED_MODEL}" in str(exc.value)


def test_all_problems_reported_at_once():
    with pytest.raises(cli.ConfigError) as exc:
        cli.load_config({})
    for name in ("MODEL", "SUPABASE_URL", "SUPABASE_SECRET_KEY", "GOOGLE_API_KEY"):
        assert f"{name} is missing or empty" in str(exc.value)
