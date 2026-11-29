param([string]$RunPrefix = "corrected-parallel-20261129", [int]$RefreshSeconds = 5)
$root = Join-Path (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path "runs\$RunPrefix"
while ($true) {
    Clear-Host
    Write-Host "Comparison: $RunPrefix  |  $(Get-Date)"
    $statusPath = Join-Path $root "status.json"
    if (Test-Path $statusPath) {
        try {
            $status = Get-Content -Raw $statusPath | ConvertFrom-Json
            Write-Host "Overall: $($status.phase)"
            if ($status.error) { Write-Host $status.error }
            foreach ($item in $status.jobs.PSObject.Properties) {
                $name = $item.Name
                $phase = $item.Value.phase
                $progressPath = Join-Path $root "$name\progress.json"
                $historyPath = Join-Path $root "$name\history.json"
                $detail = ""
                if (($phase -eq 'training') -and (Test-Path $progressPath)) {
                    $p = Get-Content -Raw $progressPath | ConvertFrom-Json
                    $detail = " $($p.phase) epoch $($p.epoch), step $($p.step)/$($p.step_limit) (UTC $($p.updated_utc))"
                }
                if (Test-Path $historyPath) {
                    try { $h = @(Get-Content -Raw $historyPath | ConvertFrom-Json); if ($h.Count) { $detail += " | last AP: $([math]::Round($h[-1].selection_mean_domain_ap, 4)), loss: $([math]::Round($h[-1].training_loss, 4))" } } catch {}
                }
                Write-Host ("{0,-20} {1,-17} {2}" -f $name, $phase, $detail)
            }
        } catch { Write-Host "Refreshing status..." }
    } else { Write-Host "Waiting for supervisor..." }
    Write-Host "`nLogs: $root\logs  |  Ctrl+C closes this view without stopping training"
    Start-Sleep -Seconds $RefreshSeconds
}
