param(
    [string]$RunPrefix = "corrected-model-comparison-v1",
    [int[]]$Seeds = @(20260920),
    [switch]$PrepareOnly
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python -PathType Leaf)) {
    throw "Run trainer\scripts\setup_windows.ps1 first."
}
$Arguments = @("--prefix", $RunPrefix, "--device", "cuda", "--seeds") + @($Seeds | ForEach-Object { "$_" })
if ($PrepareOnly) { $Arguments += "--prepare-only" }
& $Python (Join-Path $PSScriptRoot "run_corrected_comparison.py") @Arguments
if ($LASTEXITCODE -ne 0) { throw "Corrected model comparison failed with exit code $LASTEXITCODE." }
