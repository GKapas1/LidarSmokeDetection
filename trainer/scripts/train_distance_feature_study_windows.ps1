param(
    [string]$Data = "",
    [string]$Output = "",
    [ValidateSet("prepare", "train")][string]$Phase = "prepare",
    [ValidateSet("baseline", "weighted", "restricted")][string[]]$Protocols = @("baseline", "weighted", "restricted"),
    [ValidateSet("lp10r1", "lp10r3")][string[]]$LP = @("lp10r1", "lp10r3"),
    [ValidateSet("base", "range", "density", "contrast", "all")][string[]]$Features = @("base", "range", "density", "contrast", "all"),
    [int[]]$Seeds = @(20260920, 20260921),
    [switch]$SkipChecksums
)
$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$Python = Join-Path $RepoRoot ".venv\Scripts\python.exe"
if (-not (Test-Path $Python -PathType Leaf)) { throw "Run trainer\scripts\setup_windows.ps1 first." }
$ArgsList = @("--phase", $Phase, "--protocols") + $Protocols + @("--lp") + $LP + @("--features") + $Features + @("--seeds") + @($Seeds | ForEach-Object { "$_" })
if ($Data) { $ArgsList += @("--data", $Data) }
if ($Output) { $ArgsList += @("--output", $Output) }
if ($SkipChecksums) { $ArgsList += "--skip-checksums" }
& $Python -u (Join-Path $PSScriptRoot "run_distance_feature_study.py") @ArgsList
if ($LASTEXITCODE -ne 0) { throw "Distance and feature study failed with exit code $LASTEXITCODE." }
