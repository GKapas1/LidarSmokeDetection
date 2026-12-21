import ctypes
from pathlib import Path
import subprocess
import sys
state = ctypes.windll.kernel32.SetThreadExecutionState
if not state(0x80000001):
    print('WARNING: Windows sleep prevention unavailable.', flush=True)
try:
    subprocess.run([sys.executable, '-u', str(Path('trainer/scripts/run_reviewed_overnight.py').resolve())], check=True)
finally:
    state(0x80000000)
