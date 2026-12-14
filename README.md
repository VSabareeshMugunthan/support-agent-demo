# support-agent-demo

A small customer-support terminal agent built with **LangGraph**, **PydanticAI**, and **Supabase**.

Each CLI turn runs a three-step LangGraph flow (`load_memory` -> `run_agent` -> `save_memory`) backed by a PydanticAI agent with two tools (`lookup_ticket`, `create_ticket`) and Supabase persistence for support tickets and chat history.

## Architecture

- **`src/support_agent/cli.py`**: Interactive terminal loop (`python -m support_agent.cli`). Generates a UUID `session_id` per run, loads `.env`, retries temporary HTTP model errors (`429`, `500`, `503`, up to 3 attempts with `2s` / `4s` delays), and exits cleanly on `Ctrl+C` or `EOF`.
- **`src/support_agent/graph.py`**: Compiled LangGraph `StateGraph` (`load_memory` -> `run_agent` -> `save_memory`).
- **`src/support_agent/agent.py`**: PydanticAI `Agent` with `Store` injected via dependencies and two tools:
  - `lookup_ticket(ticket_id: int)` — fetches a ticket by numeric ID.
  - `create_ticket(customer_email: str, subject: str)` — creates an `open` ticket.
- **`src/support_agent/store.py`**: `Store` protocol with `SupabaseStore` for runtime persistence and `InMemoryStore` for offline tests.
- **`supabase/schema.sql`**: SQL schema for `tickets` and `messages`, `messages_session_idx`, and row-level security (RLS) enabled on both tables.
- **`tests/`**: Offline unit tests (`tests/test_agent.py`, `tests/test_cli.py`) using PydanticAI's `TestModel`, `InMemoryStore`, and mocked async graph invocations.

## Prerequisites

- Python `>=3.10`
- A [Supabase](https://supabase.com/) project (for running the CLI)
- An LLM provider API key (for example, a Google AI / Gemini API key)

## Setup

### 1. Create the Supabase schema

Open your Supabase project's **SQL Editor**, paste the contents of [`supabase/schema.sql`](supabase/schema.sql), and run it. This creates the `tickets` and `messages` tables, adds `messages_session_idx`, enables RLS on both tables, and inserts one seed ticket (`demo@example.com`).

### 2. Install Python dependencies

From the repository root (Windows):

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1   # or .venv\Scripts\activate in cmd
pip install -r requirements.txt
pip install -e .
```

(`requirements.txt` includes `pydantic-ai-slim[google]`, `langgraph`, `supabase`, `python-dotenv`, `pytest`, and `pytest-asyncio`.)

### 3. Configure environment variables

Copy `.env.example` to `.env` (`.env` is gitignored — never commit secrets):

```powershell
Copy-Item .env.example .env
```

#### Option A: Gemini (included via `pydantic-ai-slim[google]`)

```env
SUPABASE_URL=https://YOUR-PROJECT.supabase.co
SUPABASE_SECRET_KEY=your-secret-or-service-role-key
MODEL=google:gemini-3.5-flash-lite
GOOGLE_API_KEY=your-google-api-key
PYDANTIC_AI_NO_BANNER=1
```

`PYDANTIC_AI_NO_BANNER=1` hides the PydanticAI startup banner in the terminal.

#### Option B: OpenAI (default fallback in `cli.py` if `MODEL` is unset)

`.env.example` defaults `MODEL=openai:gpt-4o-mini` with `OPENAI_API_KEY=`. Note that `requirements.txt` and `pyproject.toml` install `pydantic-ai-slim[google]`; if you use an `openai:` model string, install the OpenAI extra as well (e.g., `pip install "pydantic-ai-slim[openai]"`).

### Optional: Multi-agent worktree setup (`setup.ps1`)

If you are initializing a fresh local copy with separate agent worktrees, [`setup.ps1`](setup.ps1) initializes `main`, stages files (`git add .`) and makes the initial commit, creates worktrees (`..\sad-claude` on `claude/agent-core`, `..\sad-codex` on `codex/tests`, and `..\sad-antigravity` on `antigravity/schema-docs`), and copies `.env` into each worktree if present.

## Run

### Run offline tests

Tests run completely offline without Supabase or an LLM API key:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

(Or `pytest -q` when `.venv` is activated.)

### Run the CLI

```powershell
.\.venv\Scripts\python.exe -m support_agent.cli
```

(Or `python -m support_agent.cli` when `.venv` is activated.)

Press `Ctrl+C` or send `EOF` (`Ctrl+Z` + Enter on Windows) to exit.

## Known limitations

- No per-user RLS policies yet (RLS is on, backend uses the secret key).
- No Stripe or Slack integration.
- Memory is per session, single-process CLI only.
- A retry after a model error re-runs the turn and can create a duplicate ticket.
