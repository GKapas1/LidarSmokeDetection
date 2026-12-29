from collections import Counter
from types import SimpleNamespace
import numpy as np
import pytest
import torch

from smoke_trainer.adapters import create_adapter
from smoke_trainer.data import Frame, FrameRef, _interleaved_refs
from smoke_trainer.evaluate import Calibration
from smoke_trainer.models import create_model
from smoke_trainer.predict import SmokePredictor


def test_extra_features_preserve_intensity_and_bundle_roundtrip(tmp_path):
    frame=Frame(FrameRef(0,0),'car_ros2','s','r','smoke',0.,
        np.array([[1.1,0,0],[1.2,0,0],[2.1,0,0],[0,0,0]],np.float32),
        np.array([2,6,9,100],np.float32),np.array([0,1,255,255],np.uint8))
    adapter=create_adapter('context_all_features')
    cfg={'voxel_size_m':1.,'point_validity':'finite_nonzero_xyz_and_intensity'}
    prepared=adapter.prepare(frame,cfg); f=prepared.features
    np.testing.assert_allclose(f[:,3],[2,6,9])
    np.testing.assert_allclose(f[:,4],[1.1,1.2,2.1])
    np.testing.assert_allclose(f[:,5],np.log1p([2,2,1]))
    np.testing.assert_allclose(f[:,6],[-2,2,0])
    norm=adapter.fit_normalizer([frame],cfg)
    np.testing.assert_array_equal(norm.transform(f)[:,-3:],f[:,-3:])
    params={'name':'context_local_pointnet','adapter':adapter.name,'point_widths':[4,8],
            'head_widths':[4],'context_radius_voxels':1}
    model=create_model(params['name'],len(adapter.feature_names),params).eval()
    bundle={'model_name':params['name'],'model_parameters':params,'adapter_name':adapter.name,
            'model_state':model.state_dict(),'feature_names':list(norm.feature_names),
            'normalizer':norm.to_dict(),'preprocessing':adapter.preprocessing(cfg),
            'calibration':Calibration(1.,0.).to_dict(),'threshold':.5}
    path=tmp_path/'bundle.pt'; torch.save(bundle,path)
    loaded=SmokePredictor.load(path,device='cpu')
    prediction,valid=loaded.predict(frame)
    assert np.isfinite(prediction[valid]).all()
    assert valid.tolist()==[True,True,True,False]


def test_weighted_quotas_and_reproducibility():
    chunks=[SimpleNamespace(source_domain='car_ros2',recording_id=n,condition=c)
            for n,c in [('outside_smoke','smoke'),('chaos_smoke','smoke'),('slanted_smoke','smoke'),
                        ('chaos_clean','clean_control')]]
    chunks.append(SimpleNamespace(source_domain='grandtour_ros1',recording_id='arc7',condition='smoke'))
    dataset=SimpleNamespace(chunks=chunks); refs=[FrameRef(i,0) for i in range(len(chunks))]
    profile={'car_smoke':.8,'car_clean':.1,'grandtour':.1,'outside_smoke_multiplier':2}
    sampled=list(_interleaved_refs(dataset,refs,123,1400,None,profile))
    assert sampled==list(_interleaved_refs(dataset,refs,123,1400,None,profile))
    assert Counter(r.chunk_index for r in sampled)=={0:560,1:280,2:280,3:140,4:140}
    with pytest.raises(ValueError,match='sum to one'):
        list(_interleaved_refs(dataset,refs,1,10,None,dict(profile,car_smoke=.75)))


def test_all_feature_adapters_handle_empty_frame():
    frame=Frame(FrameRef(0,0),'car_ros2','s','r','smoke',0.,np.zeros((1,3),np.float32),
                np.zeros(1,np.float32),np.array([255],np.uint8))
    for name in ('context_range','context_density','context_contrast','context_all_features'):
        adapter=create_adapter(name)
        result=adapter.prepare(frame,{'voxel_size_m':.1,'point_validity':'finite_nonzero_xyz_and_intensity'})
        assert result.features.shape==(0,len(adapter.feature_names))


def test_extra_features_train_end_to_end(tmp_path):
    from helpers import make_dataset
    from smoke_trainer.data import UnifiedDataset, create_split_plan
    from smoke_trainer.train import train_model
    manifest=make_dataset(tmp_path/'dataset')
    ds=UnifiedDataset(manifest)
    split=tmp_path/'split.json';create_split_plan(ds,split,purge_frames=1)
    config={'config_path':'test','data':{'manifest':str(manifest),'split':str(split),'voxel_size_m':1.},
      'model':{'name':'context_local_pointnet','adapter':'context_all_features',
               'point_widths':[4,8],'head_widths':[4],'context_radius_voxels':1},
      'training':{'seed':7,'device':'cpu','epochs':1,'learning_rate':.01,'weight_decay':0.,
                  'positive_weight':1.,'patience':1,'max_hours':.1,
                  'max_optimizer_steps_per_epoch':3,'frame_sampling':'interleaved',
                  'sampling_profile':{'car_smoke':1.,'car_clean':0.,'grandtour':0.,'outside_smoke_multiplier':2.}},
      'output':{'root':str(tmp_path/'runs')}}
    # The fixture domain must be classified as a car smoke recording by the sampler.
    run=train_model(config,run_name='enhanced',max_eval_frames=4)
    predictor=SmokePredictor.load(run/'bundle.pt',device='cpu')
    frame=ds.frame(ds.chunks[0],ds.load_chunk(0),0)
    probability,valid=predictor.predict(frame)
    assert np.isfinite(probability[valid]).all()


def test_distance_quotas_use_training_frames_and_are_deterministic():
    chunks = [SimpleNamespace(source_domain='car_ros2', recording_id='outside_smoke', condition='smoke'),
              SimpleNamespace(source_domain='car_ros2', recording_id='clean', condition='clean'),
              SimpleNamespace(source_domain='grandtour_ros1', recording_id='arc7', condition='smoke')]
    class Dataset:
        def __init__(self): self.chunks=chunks; self.loads=0
        def load_chunk(self, index): self.loads += 1; return {}
        def frame(self, chunk, arrays, index):
            distance=[2.,6.,9.][index]
            return SimpleNamespace(xyz=np.array([[distance,0,0]]*5), intensity=np.ones(5), label=np.ones(5))
    ds=Dataset(); refs=[FrameRef(0,i) for i in range(3)]+[FrameRef(1,0),FrameRef(2,0)]
    profile={'car_smoke':.8,'car_clean':.1,'grandtour':.1,'distance_smoke':{'share_5to8m':.15,'share_ge8m':.25,'min_points':5}}
    one=list(_interleaved_refs(ds,refs,9,1400,None,profile)); two=list(_interleaved_refs(ds,refs,9,1400,None,profile))
    assert one==two and ds.loads==1
    count=Counter(one)
    assert count[FrameRef(0,1)] >= 210 and count[FrameRef(0,2)] >= 350
    assert count[FrameRef(1,0)]==140 and count[FrameRef(2,0)]==140
    assert sum(count[FrameRef(0,i)] for i in range(3))==1120
    assert set(one)<=set(refs)
    with pytest.raises(ValueError,match='no eligible training frames'):
        list(_interleaved_refs(Dataset(), [FrameRef(0,0),FrameRef(1,0),FrameRef(2,0)],9,1400,None,profile))


def test_clean_recording_allowlist_limits_sampling():
    chunks=[SimpleNamespace(source_domain='car_ros2',recording_id=n,condition=c)
            for n,c in [('smoke','smoke'),('chaos_clean','clean'),('slanted_clean','clean'),('outside_clean','clean')]]
    chunks.append(SimpleNamespace(source_domain='grandtour_ros1',recording_id='arc7',condition='smoke'))
    ds=SimpleNamespace(chunks=chunks); refs=[FrameRef(i,0) for i in range(len(chunks))]
    profile={'car_smoke':.8,'car_clean':.1,'grandtour':.1,'clean_recordings':['chaos_clean','slanted_clean']}
    counts=Counter(r.chunk_index for r in _interleaved_refs(ds,refs,12,1400,None,profile))
    assert counts=={0:1120,1:70,2:70,4:140}
    with pytest.raises(ValueError,match='not found'):
        list(_interleaved_refs(ds,refs,12,1400,None,dict(profile,clean_recordings=['chaos_clean','missing'])))
    with pytest.raises(ValueError,match='nonempty'):
        list(_interleaved_refs(ds,refs,12,1400,None,dict(profile,clean_recordings=[])))
