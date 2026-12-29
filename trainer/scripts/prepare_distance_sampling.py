"""Prepare distance-aware sampling study against an existing reviewed split."""
import argparse, json, sys
from collections import Counter
from pathlib import Path
from smoke_trainer.data import UnifiedDataset, load_split_plan, frame_refs, _interleaved_refs
from smoke_trainer.schema import sha256_file

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--split',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--device',default='cuda');a=p.parse_args();a.data=a.data.resolve();a.split=a.split.resolve();a.output=a.output.resolve();a.output.mkdir(parents=True,exist_ok=True)
 ds=UnifiedDataset(a.data/'dataset_manifest.json');plan=load_split_plan(ds,a.split);profile={'car_smoke':.8,'car_clean':.1,'grandtour':.1,'outside_smoke_multiplier':2.,'clean_recordings':['chaos_clean','slanted_clean'],'distance_smoke':{'share_5to8m':.15,'share_ge8m':.25,'min_points':5}}
 refs=frame_refs(plan,'train');draws=list(_interleaved_refs(ds,refs,20260920,1400,None,profile));buckets=next(iter(ds._distance_sampling_cache.values())); reports={}
 for key,frames in buckets.items():
  reports[key]={'eligible_frames':len(frames),'recordings':dict(Counter(ds.chunks[r.chunk_index].recording_id for r in frames)),'frame_refs':[{'chunk':r.chunk_index,'frame':r.frame_index} for r in frames]}
 selection=set(frame_refs(plan,'selection'));calibration=set(frame_refs(plan,'calibration'));test=set(frame_refs(plan,'test'));assert not (set(refs)&(selection|calibration|test));assert all(set(b).issubset(set(refs)) for b in buckets.values())
 audit={'manifest_sha256':ds.manifest_sha256,'split_sha256':plan['split_sha256'],'minimum_valid_labelled_smoke_points':5,'rule':'ge8m takes precedence; otherwise 5to8m; only car smoke training frames','quotas_per_1400':{'ordinary_car_smoke':560,'targeted_5to8m':210,'targeted_ge8m':350,'chaos_clean':70,'slanted_clean':70,'arc7':140},'buckets':reports,'example_epoch_recordings':dict(Counter(ds.chunks[r.chunk_index].recording_id for r in draws))}; (a.output/'sampling_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
 for seed in (20260920,20260921):
  for radius in (1,3):
   name=f'distance-weighted-lp10r{radius}-base-{seed}';config=f'''[model]
name = "context_local_pointnet"
adapter = "context_voxel_points"
point_widths = [64, 128]
head_widths = [64]
context_radius_voxels = {radius}

[data]
manifest = {json.dumps(str(a.data/'dataset_manifest.json'))}
split = {json.dumps(str(a.split))}
verify_checksums = true
point_validity = "finite_nonzero_xyz_and_intensity"
voxel_size_m = 0.1

[training]
seed = {seed}
device = {json.dumps(a.device)}
epochs = 30
learning_rate = 0.001
weight_decay = 0.0001
positive_weight = 8.0
patience = 5
max_hours = 1000000.0
max_optimizer_steps_per_epoch = 1400
yaw_augmentation_deg = 180.0
pitch_augmentation_deg = 0.0
roll_augmentation_deg = 0.0
frame_sampling = "interleaved"

[training.sampling_profile]
car_smoke = 0.8
car_clean = 0.1
grandtour = 0.1
outside_smoke_multiplier = 2.0
clean_recordings = ["chaos_clean", "slanted_clean"]

[training.sampling_profile.distance_smoke]
share_5to8m = 0.15
share_ge8m = 0.25
min_points = 5

[output]
root = {json.dumps(str(a.output/'models'))}
''';(a.output/f'{name}.toml').write_text(config)
 print(json.dumps({'buckets':{k:{'frames':v['eligible_frames'],'recordings':v['recordings']} for k,v in reports.items()},'audit':str(a.output/'sampling_audit.json')},indent=2))
if __name__=='__main__':main()
