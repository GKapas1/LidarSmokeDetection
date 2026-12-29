param([int]$RefreshSeconds = 10)
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$out = Join-Path $root 'runs\distance_feature_study_v2'
while ($true) {
    Clear-Host
    Write-Host "Distance study - $(Get-Date) (Ctrl+C to stop watching)"
    $paused = Join-Path $out 'parallel_paused.json'
    if (Test-Path $paused) {
        Write-Host 'QUEUE PAUSED: current workers can finish; status counter will not update until resumed.' -ForegroundColor Yellow
    }
    $status = Join-Path $out 'parallel_status.json'
    if (Test-Path $status) {
        try {
            $s = Get-Content $status -Raw | ConvertFrom-Json
            Write-Host "Phase: $($s.phase)  Finished in phase: $($s.completed)/$($s.total)  Workers: $($s.workers)  Updated: $($s.updated_utc)"
            foreach ($name in $s.active) {
                Write-Host "`n$name"
                $progress = Join-Path $out "$name\progress.json"
                if (Test-Path $progress) { Get-Content $progress -Raw }
            }
            foreach ($err in $s.errors) { Write-Host "ERROR: $err" -ForegroundColor Red }
        } catch { Write-Host 'Waiting for status update...' }
    } else { Write-Host 'Queue status not available yet.' }
    Write-Host "`nGPU:"
    & nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
    Start-Sleep -Seconds $RefreshSeconds
}
