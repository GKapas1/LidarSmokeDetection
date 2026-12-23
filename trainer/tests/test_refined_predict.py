import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from smoke_trainer.models import ContextLocalPointNet
from smoke_trainer.refined_predict import RefinedPredictor
from smoke_trainer.refinement import correction_scores, neighborhood_features, seed_growth


def test_radius_three_blocked_inference_matches_original():
    torch.manual_seed(4)
    model = ContextLocalPointNet(7, [4, 8], [4], context_radius_voxels=3).eval()
    xyz = torch.arange(600)
    features = torch.cat((torch.randn(600, 4), torch.stack((xyz, xyz % 7, xyz % 11), dim=1)), dim=1)
    with torch.enable_grad():
        expected = model(features).detach()
    with torch.no_grad():
        actual = model(features)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_correction_and_growth_match_overnight_rules():
    xyz = np.array([[0, 0, .1], [.05, 0, .1], [1, 0, .1], [2, 0, .1]], dtype=np.float32)
    scores = np.array([.95, .5, .2, .99])
    valid = np.array([True, True, True, False])
    frame = SimpleNamespace(xyz=xyz)
    base = SimpleNamespace(threshold=.8, predict=lambda _: (scores, valid))
    weights = np.array([.3, .1, .2, -.4])
    predictor = RefinedPredictor(base, weights, .9, .2)
    output = predictor.predict(frame)
    corrected = correction_scores(scores, neighborhood_features(xyz, scores, valid, .8), weights)
    expected, added = seed_growth(xyz, corrected, valid, .9, .4, radius=.2)
    np.testing.assert_array_equal(output['correction_then_growth'], expected)
    np.testing.assert_array_equal(output['corrected_growth_added'], added)
    assert all(not output[method][-1] for method in ('plain', 'growth', 'correction', 'correction_then_growth'))


def test_rejects_mismatched_refinement(tmp_path):
    bundle = tmp_path / 'bundle.pt'; bundle.write_bytes(b'wrong bundle')
    refinement = tmp_path / 'frozen.json'; refinement.write_text(json.dumps({'bundle_sha256': 'wrong'}))
    with pytest.raises(ValueError, match='do not match'):
        RefinedPredictor.load(bundle, refinement, device='cpu')
