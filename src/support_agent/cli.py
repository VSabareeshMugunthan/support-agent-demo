"""Chat in the terminal: python -m support_agent.cli"""
import asyncio, os, sys, uuid
from collections import Counter
from dotenv import load_dotenv
from pydantic_ai.exceptions import ModelHTTPError
from .agent import SUPPORT_POLICY, build_agent
from .graph import build_graph
from .store import SupabaseStore, WriteTracker

RETRY_STATUSES = {429, 500, 503}
RETRY_DELAYS = (2, 4)  # seconds between the 3 attempts
SUPPORTED_MODEL = "google:gemini-3.5-flash-lite"
SUPPORTED_PROVIDER = "google"  # the only prefix the installed pydantic-ai accepts for Gemini
PARTIAL = "[the request may have partly completed; check before trying again]"


class ConfigError(Exception):
    pass


def load_config(env=os.environ) -> dict:
    """Check required settings. Error messages name variables only, never their values."""
    def get(name):
        return (env.get(name) or "").strip()

    problems = [f"{n} is missing or empty: set it in .env (see .env.example)"
                for n in ("MODEL", "SUPABASE_URL", "SUPABASE_SECRET_KEY") if not get(n)]
    model = get("MODEL")
    if model:
        provider, _, name = model.partition(":")
        if provider.strip() != SUPPORTED_PROVIDER:
            problems.append(f"MODEL uses an unsupported provider (only '{SUPPORTED_PROVIDER}:' "
                            f"is supported): set MODEL={SUPPORTED_MODEL}")
        elif not name.strip():
            problems.append(f"MODEL has no model name after '{SUPPORTED_PROVIDER}:': "
                            f"set MODEL={SUPPORTED_MODEL}")
    # only Gemini is supported, so its key is always required (GEMINI_API_KEY is the legacy name)
    if not (get("GOOGLE_API_KEY") or get("GEMINI_API_KEY")):
        problems.append("GOOGLE_API_KEY is missing or empty: the Gemini model needs it, set it in .env")
    if problems:
        raise ConfigError("configuration error:\n" + "\n".join(f"  - {p}" for p in problems))
    return {"model": model, "supabase_url": get("SUPABASE_URL"),
            "supabase_key": get("SUPABASE_SECRET_KEY")}


async def get_reply(app, state, writes: WriteTracker):
    """Run the graph, retrying temporary model errors. Prints a message and returns None on failure.

    Never retries once `writes` saw a write attempt in this turn: replaying the graph could
    create a second ticket or duplicate chat messages. This is at-most-once replay, not
    exactly-once execution.
    """
    writes.write_attempted = False
    state = {**state, "used": Counter()}  # one tool budget for the message, however often it is retried
    for delay in (*RETRY_DELAYS, None):
        try:
            return (await app.ainvoke(state))["reply"]
        except Exception as e:  # noqa: BLE001 - classified below
            if writes.write_attempted:
                print(PARTIAL)
                return None
            if not isinstance(e, ModelHTTPError):  # timeouts, connection errors etc.
                print(f"[agent error: {type(e).__name__}, try again]")
                return None
            if delay is None or e.status_code not in RETRY_STATUSES:
                print(f"[model unavailable ({e.status_code}), try again in a minute]")
                return None
        await asyncio.sleep(delay)


async def main():
    load_dotenv()
    cfg = load_config()
    writes = WriteTracker(SupabaseStore(cfg["supabase_url"], cfg["supabase_key"]))
    def log_decision(decision):
        if not decision.allowed:
            print(f"[guard] {decision.tool} blocked: {decision.reason}")

    app = build_graph(build_agent(cfg["model"], SUPPORT_POLICY, log_decision), writes)
    session = str(uuid.uuid4())
    print(f"session {session} (ctrl+c to quit)")
    while True:
        try:
            text = input("you> ").strip()
        except EOFError:  # ctrl+z / ctrl+d or piped input ran out
            print()
            return
        if text:
            reply = await get_reply(app, {"session_id": session, "user_input": text}, writes)
            if reply is not None:
                print("agent>", reply)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except ConfigError as e:
        sys.exit(str(e))
    except KeyboardInterrupt:  # ctrl+c
        print()
