param([ValidateRange(1, 3600)][int]$RefreshSeconds = 10)
$root = (Resolve-Path (Join-Path $PSScriptRoot '..\..')).Path
$out = Join-Path $root 'runs\generalization_pilot_v1'
while ($true) {
    Clear-Host
    Write-Host "Generalization pilot - $(Get-Date) (Ctrl+C stops only this watcher)"
    foreach ($name in @('a0-20260920', 'a2-20260920')) {
        Write-Host "`n$name"
        $run = Join-Path $out "models\$name"
        $progress = Join-Path $run 'progress.json'
        if ((Test-Path (Join-Path $run 'bundle.pt')) -and (Test-Path (Join-Path $run 'selection_metrics.json'))) {
            Write-Host 'Completed: bundle and selection metrics saved.' -ForegroundColor Green
        } elseif (Test-Path $progress) {
            try {
                $p = Get-Content $progress -Raw | ConvertFrom-Json
                Write-Host "Phase: $($p.phase); epoch: $($p.epoch); step: $($p.step) / $($p.step_limit); updated (UTC): $($p.updated_utc)"
            } catch { Write-Host 'Progress is being updated.' }
        } else { Write-Host 'Waiting for progress file.' }
        $log = Join-Path $out "logs\$name.log"
        if (Test-Path $log) { Get-Content $log -Tail 4 }
    }
    $queueError = Join-Path $out 'pilot_queue.stderr.log'
    if ((Test-Path $queueError) -and (Get-Item $queueError).Length -gt 0) {
        Write-Host "`nQueue errors:" -ForegroundColor Red
        Get-Content $queueError -Tail 8
    }
    Write-Host "`nGPU:"
    & nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv
    Start-Sleep -Seconds $RefreshSeconds
}
