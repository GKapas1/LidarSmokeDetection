"""Resume failed jobs after the original comparison supervisor exits."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from run_corrected_comparison import compare

repo = Path(__file__).resolve().parents[2]
root = repo / 'runs/corrected-parallel-20261129'
pid = int(sys.argv[1])
while True:
    result = subprocess.run(['powershell', '-NoProfile', '-Command', f'if (Get-Process -Id {pid} -ErrorAction SilentlyContinue) {{ exit 0 }} else {{ exit 1 }}'], capture_output=True)
    extra = subprocess.run(['powershell', '-NoProfile', '-Command', 'if (Get-Process -Id 18508 -ErrorAction SilentlyContinue) { exit 0 } else { exit 1 }'], capture_output=True)
    if result.returncode != 0 and extra.returncode != 0:
        break
    time.sleep(10)
state_path = root / 'status.json'
state = json.loads(state_path.read_text(encoding='utf-8'))
jobs = json.loads((root / 'setup/jobs.json').read_text(encoding='utf-8'))
def save():
    tmp = root / 'status.json.tmp'
    tmp.write_text(json.dumps(state, indent=2) + '\n', encoding='utf-8')
    os.replace(tmp, state_path)
def now():
    return datetime.now(timezone.utc).isoformat()
state['phase'] = 'recovering failed runs'
save()
for job in jobs:
    name = job['name']
    if state['jobs'][name]['phase'] != 'failed':
        continue
    run = root / name
    with (root / 'logs' / (name + '-recovery.log')).open('w', encoding='utf-8', buffering=1) as log:
        try:
            cli = [sys.executable, '-u', '-m', 'smoke_trainer.cli']
            if not (run / 'bundle.pt').exists():
                if not (run / 'last.pt').exists() or not (run / 'history.json').exists():
                    raise RuntimeError('No complete checkpoint and history available for resumption')
                state['jobs'][name] = {'phase': 'resuming training', 'started_utc': now()}
                save()
                subprocess.run([*cli, 'train', '--config', job['config'], '--resume-run', str(run)], cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True)
            for test in ('car', 'arc6'):
                output = run / (test + '_test_metrics.json')
                if not output.exists():
                    state['jobs'][name] = {'phase': 'evaluating ' + test, 'started_utc': now()}
                    save()
                    subprocess.run([*cli, 'evaluate', '--bundle', str(run / 'bundle.pt'), '--manifest', job[test + '_manifest'], '--split', job[test + '_split'], '--partition', 'test', '--output', str(output), '--device', 'cuda'], cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True)
            state['jobs'][name] = {'phase': 'completed', 'finished_utc': now(), 'resumed': True}
        except Exception:
            traceback.print_exc(file=log)
            state['jobs'][name] = {'phase': 'failed', 'finished_utc': now(), 'log': log.name}
        save()
        compare(root, jobs)
state['phase'] = 'completed' if all(j['phase'] == 'completed' for j in state['jobs'].values()) else 'finished with failures'
state['finished_utc'] = now()
save()
