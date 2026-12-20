import ctypes
import subprocess
import sys
from pathlib import Path
root = Path.cwd()
state = ctypes.windll.kernel32.SetThreadExecutionState
if not state(0x80000001):
    print('WARNING: Windows sleep prevention unavailable.', flush=True)
try:
    for script, args in [
        ('configure_reviewed_lp_batch.py', []),
        ('run_reviewed_lp_batch.py', []),
        ('evaluate_reviewed_lp_batch.py', ['--device', 'cuda']),
        ('summarize_reviewed_lp_batch.py', []),
    ]:
        print(f'START {script}', flush=True)
        subprocess.run([sys.executable, '-u', str(root / 'trainer' / 'scripts' / script), *args], cwd=root, check=True)
        print(f'COMPLETE {script}', flush=True)
    print('BATCH COMPLETE', flush=True)
finally:
    state(0x80000000)
