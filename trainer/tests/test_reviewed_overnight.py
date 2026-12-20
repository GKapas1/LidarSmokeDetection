from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

from smoke_trainer.data import FrameRef, temporal_target_refs

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_reviewed_overnight import VARIANTS, confirmation, recipes


def test_spatial_queue_and_confirmation_counts():
    jobs = recipes()
    assert len(jobs) == 50
    assert sum(job['family'] == 'spatial' for job in jobs) == 20
    assert sum(job['family'] == 'lv' for job in jobs) == 9
    extra = confirmation(list(VARIANTS)[:5])
    assert len(extra) == 10
    assert len({job['name'] for job in jobs + extra}) == 60


def test_temporal_targets_accept_reviewed_nanosecond_timestamps(tmp_path):
    ns = np.array([1_700_000_000_000_000_000 + i * 100_000_000 for i in range(7)], dtype=np.int64)
    path = tmp_path / 'chunk.npz'
    np.savez(path, frame_time_ns=ns)
    dataset = SimpleNamespace(chunks=[SimpleNamespace(path=path)])
    plan = {'roles': {'test': [{'chunk_index': 0, 'ranges': [[0, 7]]}]}}
    assert temporal_target_refs(dataset, plan, 'test', history_length=5, maximum_time_gap_s=.25) == [
        FrameRef(0, 4), FrameRef(0, 5), FrameRef(0, 6)]


def test_refinement_reports_all_methods(monkeypatch):
    import evaluate_reviewed_overnight as runner

    frame = SimpleNamespace(
        xyz=np.array([[0., 0., 0.1], [.05, 0., .1], [1., 0., .1]], dtype=np.float32),
        intensity=np.array([5., 1., 5.]), label=np.array([1, 0, 0]), session_id='car')
    predictor = SimpleNamespace(threshold=.8, predict=lambda _: (np.array([.9, .5, .1]), np.ones(3, dtype=bool)))
    monkeypatch.setattr(runner, 'frames', lambda dataset, refs: iter([frame]))
    report = runner.evaluate(None, [], predictor, np.zeros(4), .8)['car']
    assert set(report['metrics']) == {'plain', 'growth', 'correction', 'correction_then_growth'}
    assert report['metrics']['plain']['tp'] == 1
    assert report['metrics']['growth']['fp'] == 1
    assert report['metrics']['correction'] == report['metrics']['plain']
    assert report['metrics']['correction_then_growth'] == report['metrics']['growth']
