"""Offline CLI tests: fake app, no network, no real sleeping."""
from unittest.mock import AsyncMock
from pydantic_ai.exceptions import ModelHTTPError
from support_agent import cli


async def test_get_reply_retries_after_503(monkeypatch):
    sleep = AsyncMock()
    monkeypatch.setattr(cli.asyncio, "sleep", sleep)
    error = ModelHTTPError(503, "fake-model")
    app = AsyncMock()
    app.ainvoke.side_effect = [error, error, {"reply": "hello"}]

    assert await cli.get_reply(app, {"session_id": "s1", "user_input": "hi"}) == "hello"
    assert app.ainvoke.await_count == 3
    assert [c.args for c in sleep.await_args_list] == [(2,), (4,)]


STATE = {"session_id": "s1", "user_input": "hi"}


async def test_get_reply_gives_up_after_three_503s(monkeypatch, capsys):
    sleep = AsyncMock()
    monkeypatch.setattr(cli.asyncio, "sleep", sleep)
    app = AsyncMock()
    app.ainvoke.side_effect = ModelHTTPError(503, "fake-model")

    assert await cli.get_reply(app, STATE) is None
    assert capsys.readouterr().out == "[model unavailable (503), try again in a minute]\n"
    assert app.ainvoke.await_count == 3
    assert [c.args for c in sleep.await_args_list] == [(2,), (4,)]


async def test_get_reply_does_not_retry_401(monkeypatch, capsys):
    sleep = AsyncMock()
    monkeypatch.setattr(cli.asyncio, "sleep", sleep)
    app = AsyncMock()
    app.ainvoke.side_effect = ModelHTTPError(401, "fake-model")

    assert await cli.get_reply(app, STATE) is None
    assert capsys.readouterr().out == "[model unavailable (401), try again in a minute]\n"
    assert app.ainvoke.await_count == 1
    sleep.assert_not_awaited()


async def test_get_reply_reports_non_http_error_without_retry(monkeypatch, capsys):
    sleep = AsyncMock()
    monkeypatch.setattr(cli.asyncio, "sleep", sleep)
    app = AsyncMock()
    app.ainvoke.side_effect = TimeoutError("slow")

    assert await cli.get_reply(app, STATE) is None
    assert capsys.readouterr().out == "[agent error: TimeoutError, try again]\n"
    assert app.ainvoke.await_count == 1
    sleep.assert_not_awaited()


async def test_get_reply_works_again_after_error(monkeypatch):
    monkeypatch.setattr(cli.asyncio, "sleep", AsyncMock())
    app = AsyncMock()
    app.ainvoke.side_effect = [TimeoutError("slow"), {"reply": "hello"}]

    assert await cli.get_reply(app, STATE) is None
    assert await cli.get_reply(app, STATE) == "hello"
