param(
  [string]$Data = "data\training\smoke_reviewed_split_arc6_test_20261223_v1",
  [string]$Split = "runs\offline_mining_v1\study_split_single.json",
  [string]$Weights = "runs\offline_mining_v1\full",
  [string]$Output = "runs\generalization_study_v1",
  [string[]]$Experiments = @('a0','a1','a2','a3','a4','a5','a6','a7','a9'),
  [int[]]$Seeds = @(20260920,20260921),
  [ValidateSet(1,2)][int]$Workers = 2,
  [ValidateSet('none','outside','arc6','both')][string]$Evaluations = 'both',
  [string]$OutsideSplit = 'runs\distance_feature_study_v2\outside_selection_split.json',
  [switch]$PrepareOnly
)
$ErrorActionPreference = 'Stop'
$python = Join-Path (Get-Location) '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) { throw "Missing virtual environment: $python" }
$argsList = @('trainer\scripts\run_generalization_study.py','--data',$Data,'--split',$Split,'--weights',$Weights,'--output',$Output,'--device','cuda','--workers',"$Workers",'--evaluations',$Evaluations,'--outside-split',$OutsideSplit,'--experiments') + $Experiments + @('--seeds') + ($Seeds | ForEach-Object { "$_" })
if ($PrepareOnly) { $argsList += '--prepare-only' }
& $python @argsList
if ($LASTEXITCODE -ne 0) { throw "Study failed with exit code $LASTEXITCODE" }
