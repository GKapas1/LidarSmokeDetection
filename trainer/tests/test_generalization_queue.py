import importlib.util
from pathlib import Path
import threading
import time
import pytest

spec = importlib.util.spec_from_file_location('study', Path(__file__).parents[1] / 'scripts' / 'run_generalization_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_two_workers_run_different_jobs_concurrently(tmp_path):
    barrier = threading.Barrier(2, timeout=5)
    started = []
    lock = threading.Lock()
    def job(name, path, output):
        with lock: started.append(name)
        barrier.wait()
        return 0
    study.run_queue([('a', tmp_path/'a'), ('b', tmp_path/'b')], tmp_path, 2, job)
    assert sorted(started) == ['a', 'b']


def test_failure_prevents_scheduling_new_jobs(tmp_path):
    started = []
    def job(name, path, output):
        started.append(name)
        if name == 'a': return 1
        time.sleep(.1)
        return 0
    with pytest.raises(RuntimeError, match='a: exit code 1'):
        study.run_queue([(n, tmp_path/n) for n in ('a','b','c')], tmp_path, 2, job)
    assert 'c' not in started


def test_completed_job_is_skipped(tmp_path):
    run = tmp_path/'models'/'a'; run.mkdir(parents=True)
    (run/'bundle.pt').touch(); (run/'selection_metrics.json').touch()
    assert study.run_job('a', tmp_path/'missing', tmp_path) == 0
