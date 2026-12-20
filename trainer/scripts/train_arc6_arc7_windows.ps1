param(
    [string]$Python = ".\.venv\Scripts\python.exe",
    [ValidateSet("prepare", "train", "evaluate", "all")]
    [string]$Phase = "all",
    [string[]]$Models = @("l1", "lp60", "lp12", "g1", "gt"),
    [int[]]$Seeds = @(20260920)
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
Push-Location $RepoRoot
try {
    & $Python .\trainer\scripts\run_arc6_train_arc7_test.py --phase $Phase --models $Models --seeds $Seeds
    if ($LASTEXITCODE -ne 0) { throw "ARC6/ARC7 runner failed with exit code $LASTEXITCODE" }
} finally {
    Pop-Location
}
