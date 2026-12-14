# AGENTS.md — shared rules for every coding agent

## Project
`support-agent-demo`: a small customer-support agent.
LangGraph flow -> PydanticAI agent -> tools (`lookup_ticket`, `create_ticket`) -> Supabase (tickets + chat memory).

## Branches / worktrees
- `claude/agent-core`      — Claude Code: `src/support_agent/` (graph, agent, tools)
- `codex/tests`            — Codex: `tests/`
- `antigravity/schema-docs`— Antigravity: `supabase/`, `README.md`, docs
Stay in your lane. Touching another lane's files = open a PR and say why.

## Hard rules
- NEVER commit secrets. `.env` is gitignored; only `.env.example` is committed.
- Stripe: test mode keys only (`sk_test_...`).
- Run `pytest -q` before every commit. Red tests = no commit.
- One agent writes, a different agent reviews before merge to `main`.
- Do not claim features in README that are not implemented and tested.
- Small commits, conventional messages (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).

## Run
```
python -m venv .venv && .venv\Scripts\activate   # Windows
pip install -r requirements.txt
pip install -e .
pytest -q
python -m support_agent.cli
```
