# Run once from inside the support-agent-demo folder (PowerShell)
git init -b main
git add .
git commit -m "chore: scaffold repo, agent rules, schema"
git worktree add ..\sad-claude      -b claude/agent-core
git worktree add ..\sad-codex       -b codex/tests
git worktree add ..\sad-antigravity -b antigravity/schema-docs
# .env is gitignored, so copy it into each worktree yourself:
foreach ($w in "..\sad-claude","..\sad-codex","..\sad-antigravity") { if (Test-Path .env) { Copy-Item .env $w } }
git worktree list
