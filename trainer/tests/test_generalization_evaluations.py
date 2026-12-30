import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

spec = importlib.util.spec_from_file_location('generalization_evaluation_study',
    Path(__file__).parents[1] / 'scripts' / 'run_generalization_study.py')
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


def test_evaluations_freeze_results_and_resume(tmp_path):
    output = tmp_path / 'output'
    run = output / 'models' / 'a0-20260920'
    run.mkdir(parents=True)
    (run / 'bundle.pt').write_bytes(b'frozen model')
    (run / 'split.json').write_bytes(b'run split')
    data = tmp_path / 'data'; data.mkdir()
    (data / 'dataset_manifest.json').write_bytes(b'manifest')
    split = tmp_path / 'split.json'; split.write_bytes(b'training split')
    outside = tmp_path / 'outside.json'; outside.write_bytes(b'outside split')
    jobs = [('a0-20260920', tmp_path / 'config.toml')]
    calls = []
    def fake_run(command, **kwargs):
        calls.append(command)
        metric = {'precision': .5, 'recall': .5, 'f1': .5, 'false_positive_rate': .1, 'threshold': .4}
        report = {'metrics': {'overall': metric}, 'transfer_strata': {'by_range': {'ge8m':
                  {'positives': 10, 'true_positive': 5, 'recall': .5, 'false_positive_rate': .1}}}}
        Path(command[command.index('--output') + 1]).write_text(json.dumps(report), encoding='utf-8')
        return SimpleNamespace(returncode=0)
    with patch.object(study.subprocess, 'run', side_effect=fake_run):
        study.run_evaluations(jobs, output, data, split, outside, 'both', 'cpu')
        assert len(calls) == 2
        assert (output / 'evaluation_freeze.json').is_file()
        assert (output / 'evaluation_comparison.csv').is_file()
        assert (run / 'outside_selection_metrics.binding.json').is_file()
        assert (run / 'arc6_test_metrics.binding.json').is_file()
        study.run_evaluations(jobs, output, data, split, outside, 'both', 'cpu')
        assert len(calls) == 2
        (run / 'bundle.pt').write_bytes(b'different model')
        with pytest.raises(ValueError, match='freeze differs'):
            study.run_evaluations(jobs, output, data, split, outside, 'both', 'cpu')
