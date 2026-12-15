# support-agent-demo

A small customer-support terminal agent built with **LangGraph**, **PydanticAI**, and **Supabase**.

Each CLI turn runs a three-step LangGraph flow (`load_memory` -> `run_agent` -> `save_memory`) backed by a PydanticAI agent with two tools (`lookup_ticket`, `create_ticket`) and Supabase persistence for support tickets and chat history.

## Architecture

- **`src/support_agent/cli.py`**: Interactive terminal loop (`python -m support_agent.cli`). Loads `.env`, then validates configuration at startup (`load_config()`) and exits on missing/invalid settings listing every problem by variable name only. Generates a UUID `session_id` per run, retries temporary HTTP model errors (`429`, `500`, `503`, up to 3 attempts with `2s` / `4s` delays) only when no write was attempted that turn, prints `[the request may have partly completed; check before trying again]` if an error occurs after a write attempt, reports other errors without retrying, and exits cleanly on `Ctrl+C` or `EOF`.
- **`src/support_agent/graph.py`**: Compiled LangGraph `StateGraph` (`load_memory` -> `run_agent` -> `save_memory`).
- **`src/support_agent/agent.py`**: PydanticAI `Agent` with `Store` injected via dependencies and two tools:
  - `lookup_ticket(ticket_id: int)` — fetches a ticket by numeric ID.
  - `create_ticket(customer_email: str, subject: str)` — creates an `open` ticket.
- **`src/support_agent/store.py`**: `Store` protocol with `SupabaseStore` for runtime persistence (loading up to 20 recent messages per session ordered by `created_at` and `id`), `WriteTracker` (wraps a `Store` and marks `write_attempted` before delegating `create_ticket` and `save_message`), and `InMemoryStore` for offline tests.
- **`supabase/schema.sql`**: SQL schema for `tickets` and `messages`, `messages_session_idx`, row-level security (RLS) enabled on both tables, and a seed ticket row.
- **`tests/`**: Offline unit tests (`tests/test_agent.py`, `tests/test_cli.py`, `tests/test_store.py`) using `FunctionModel`-scripted runs of the real graph alongside `TestModel`, `InMemoryStore`, `FailingStore`, fake Supabase query mocks, and `AsyncMock`.

## Prerequisites

- Python `>=3.10`
- A [Supabase](https://supabase.com/) project (for running the CLI)
- A Google AI / Gemini API key (for running the CLI)

## Setup

### (a) Basic CLI use

1. **Create a virtual environment and install dependencies** (Windows):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1   # or .venv\Scripts\activate in cmd
   pip install -r requirements.txt
   pip install -e .
   ```

   `pip install -e .` is required so the `support_agent` package in `src/` is importable. `requirements.txt` includes `pydantic-ai-slim[google]`, `langgraph`, `supabase`, `python-dotenv`, `pytest`, and `pytest-asyncio`.

   If PowerShell blocks `Activate.ps1`, run commands directly through the venv Python instead:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   .\.venv\Scripts\python.exe -m pip install -e .
   ```

   (Similarly, run `.\.venv\Scripts\python.exe -m pytest -q` and `.\.venv\Scripts\python.exe -m support_agent.cli` without activating.)

2. **Configure `.env`** (without overwriting an existing `.env`; `.env` is gitignored — never commit secrets):

   ```powershell
   if (-not (Test-Path .env)) { Copy-Item .env.example .env }
   ```

   Fill in `.env` with your credentials and settings:

   ```env
   SUPABASE_URL=https://YOUR-PROJECT.supabase.co
   SUPABASE_SECRET_KEY=your-secret-or-service-role-key
   MODEL=google:gemini-3.5-flash-lite
   GOOGLE_API_KEY=your-google-api-key
   PYDANTIC_AI_NO_BANNER=1
   ```

   - `SUPABASE_URL`: Your Supabase project URL (required).
   - `SUPABASE_SECRET_KEY`: Server-side only (required); never use in a frontend or commit to git.
   - `MODEL`: Required; only the `google:` provider with a non-empty model name is accepted (e.g., `google:gemini-3.5-flash-lite`, using `pydantic-ai-slim[google]`). `google-gla:`, `openai:`, and empty model names like `google:` are rejected.
   - `GOOGLE_API_KEY`: Your Google AI / Gemini API key (required; `GEMINI_API_KEY` also accepted).
   - `PYDANTIC_AI_NO_BANNER=1` (optional): Hides the PydanticAI startup banner in the terminal.

   If any required variable is missing or blank, or `MODEL` is invalid, the CLI exits at startup listing every problem by variable name only, never printing credential values.

3. **Create the Supabase schema (run once)**:

   Open your Supabase project's **SQL Editor**, paste the contents of [`supabase/schema.sql`](supabase/schema.sql), and run it **once**. This creates the `tickets` and `messages` tables, adds `messages_session_idx`, enables RLS on both tables, and inserts one seed ticket (`demo@example.com`).

   > **Warning:** Re-running [`supabase/schema.sql`](supabase/schema.sql) inserts a duplicate `'Seed ticket'` row into `tickets` each time.

4. **Run the CLI**:

   ```powershell
   .\.venv\Scripts\python.exe -m support_agent.cli
   ```

   (Or `python -m support_agent.cli` when `.venv` is activated.) Press `Ctrl+C` or send `EOF` (`Ctrl+Z` + Enter on Windows) to exit.

### (b) Optional multi-agent worktree setup

[`setup.ps1`](setup.ps1) creates sibling worktrees for parallel agent work (`..\sad-claude` on `claude/agent-core`, `..\sad-codex` on `codex/tests`, and `..\sad-antigravity` on `antigravity/schema-docs`):

- Initializes `.git` with `main` if not already initialized, and requires at least one existing commit on `main`.
- Skips any worktree directory that already exists.
- Does **not** stage files, make commits, or copy `.env` files — staging/committing are manual, and credentials must be configured only where needed (offline tests require none).

```powershell
.\setup.ps1
```

## Run offline tests

Tests run completely offline without Supabase, `.env`, or an LLM API key:

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

(Or `pytest -q` when `.venv` is activated.)

## Known limitations

- No per-user RLS policies yet (RLS is on, backend uses the secret key).
- Database role grants are not hardened in `schema.sql`; demo scope only, not production-ready.
- No Stripe or Slack integration.
- Memory is per session, single-process CLI only.
- After a possible write (a ticket or message write was attempted), the CLI does not retry automatically; it prints `[the request may have partly completed; check before trying again]`.
- This is not exactly-once: there is no idempotency key, so retrying by hand can still create a duplicate ticket or duplicate messages.
- Write tracking is per process and assumes one turn at a time.
- No test covers `main()`'s wiring (passing the shared `WriteTracker` to the graph and `get_reply`).
- Tests are offline only (no live Supabase or Gemini calls).
- `pip-audit` (15 Dec 2026) reports 4 advisories (`PYSEC-2026-4403` to `4406`) in `orjson` 3.13.0, a transitive dependency via LangGraph; no fixed release was available at the time. Demo scope; re-check before any production use.

## License

MIT — see [LICENSE](LICENSE).
