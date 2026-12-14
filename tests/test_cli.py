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
