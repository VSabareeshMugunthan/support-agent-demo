"""Chat in the terminal: python -m support_agent.cli"""
import asyncio, os, uuid
from dotenv import load_dotenv
from pydantic_ai.exceptions import ModelHTTPError
from .agent import build_agent
from .graph import build_graph
from .store import SupabaseStore

RETRY_STATUSES = {429, 500, 503}
RETRY_DELAYS = (2, 4)  # seconds between the 3 attempts


async def get_reply(app, state):
    """Run the graph, retrying temporary model errors. Prints a message and returns None on failure."""
    for delay in (*RETRY_DELAYS, None):
        try:
            return (await app.ainvoke(state))["reply"]
        except ModelHTTPError as e:
            if delay is None or e.status_code not in RETRY_STATUSES:
                print(f"[model unavailable ({e.status_code}), try again in a minute]")
                return None
        except Exception as e:  # timeouts, connection errors etc.: report, don't retry
            print(f"[agent error: {type(e).__name__}, try again]")
            return None
        await asyncio.sleep(delay)


async def main():
    load_dotenv()
    store = SupabaseStore(os.environ["SUPABASE_URL"], os.environ["SUPABASE_SECRET_KEY"])
    app = build_graph(build_agent(os.getenv("MODEL", "openai:gpt-4o-mini")), store)
    session = str(uuid.uuid4())
    print(f"session {session} (ctrl+c to quit)")
    while True:
        try:
            text = input("you> ").strip()
        except EOFError:  # ctrl+z / ctrl+d or piped input ran out
            print()
            return
        if text:
            reply = await get_reply(app, {"session_id": session, "user_input": text})
            if reply is not None:
                print("agent>", reply)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:  # ctrl+c
        print()
