import json
from types import SimpleNamespace
import numpy as np
import pytest
from smoke_trainer.loss_weights import MinedWeights, range_weights
from smoke_trainer.schema import sha256_file


def frame():
    return SimpleNamespace(ref=SimpleNamespace(chunk_index=1, frame_index=2),
                           xyz=np.array([[2,0,0],[3,0,0],[5,0,0],[8,0,0],[9,0,0]], dtype=np.float32),
                           label=np.array([1,1,1,1,0]))


def test_range_boundaries_and_negative_weight():
    np.testing.assert_array_equal(range_weights(frame(), 8, [8,12,16,16]), [1,1.5,2,2,1])


def test_mined_weights_and_reject_smoke(tmp_path):
    manifest=tmp_path/'manifest'; split=tmp_path/'split'; manifest.write_text('m'); split.write_text('s')
    (tmp_path/'metadata.json').write_text(json.dumps({'status':'complete','max_frames':None,'manifest_sha256':sha256_file(manifest),'split_sha256':sha256_file(split)}))
    path=tmp_path/'001_000002.npz'
    np.savez(path, indices=np.array([4],dtype=np.uint32), weights=np.array([4]), point_count=5)
    store=MinedWeights(tmp_path,manifest,split)
    np.testing.assert_array_equal(store.for_frame(frame()),[1,1,1,1,4])
    string_path_store=MinedWeights(str(tmp_path), str(manifest), str(split))
    np.testing.assert_array_equal(string_path_store.for_frame(frame()),[1,1,1,1,4])
    np.savez(path, indices=np.array([0],dtype=np.uint32), weights=np.array([4]), point_count=5)
    with pytest.raises(ValueError): store.for_frame(frame())
    split.write_text('changed')
    with pytest.raises(ValueError): MinedWeights(tmp_path,manifest,split)
