# Create sibling worktrees. Staging and committing are always manual.
$ErrorActionPreference = 'Stop'

if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot '.git'))) {
    git -C $PSScriptRoot init -b main
    if ($LASTEXITCODE -ne 0) { throw 'Git initialization failed.' }
}

git -C $PSScriptRoot rev-parse --verify --quiet 'refs/heads/main^{commit}' | Out-Null
if ($LASTEXITCODE -ne 0) {
    throw 'A commit on main is required. Stage reviewed files individually, inspect git diff --cached, run pytest -q, commit manually and rerun setup.ps1.'
}

$worktrees = [ordered]@{
    'sad-claude'      = 'claude/agent-core'
    'sad-codex'       = 'codex/tests'
    'sad-antigravity' = 'antigravity/schema-docs'
}

foreach ($name in $worktrees.Keys) {
    $path = Join-Path (Split-Path -Parent $PSScriptRoot) $name
    $branch = $worktrees[$name]
    if (Test-Path -LiteralPath $path) {
        Write-Warning "Skipping existing path $path. Check git worktree list for $branch."
        continue
    }

    git -C $PSScriptRoot show-ref --verify --quiet "refs/heads/$branch"
    if ($LASTEXITCODE -eq 0) {
        git -C $PSScriptRoot worktree add $path $branch
    } elseif ($LASTEXITCODE -eq 1) {
        git -C $PSScriptRoot worktree add -b $branch $path refs/heads/main
    } else {
        throw "Could not check branch $branch."
    }
    if ($LASTEXITCODE -ne 0) { throw "Could not create worktree for $branch." }
}

git -C $PSScriptRoot worktree list
Write-Host 'No .env files were copied. Configure credentials only where needed. Offline tests require none.'
