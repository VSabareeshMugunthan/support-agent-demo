"""Chat in the terminal: python -m support_agent.cli"""
import asyncio, os, uuid
from dotenv import load_dotenv
from .agent import build_agent
from .graph import build_graph
from .store import SupabaseStore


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
            out = await app.ainvoke({"session_id": session, "user_input": text})
            print("agent>", out["reply"])


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:  # ctrl+c
        print()
