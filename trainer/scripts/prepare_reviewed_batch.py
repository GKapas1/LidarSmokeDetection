import json,sys,copy
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2]; sys.path.insert(0,str(ROOT/'trainer/scripts'))
from smoke_trainer.data import UnifiedDataset,load_split_plan
from smoke_trainer.schema import sha256_file
from prepare_arc6_train_arc7_test import make_split
from run_arc6_train_arc7_test import config,RECIPES
from smoke_trainer.config import load_config
out=ROOT/'data/training/reviewed_arc7_arc6_batch_v1'; out.mkdir(parents=True,exist_ok=True); (out/'chunks').mkdir(exist_ok=True)
old=ROOT/'data/training/arc6_train_arc7_test_v1'; manifest=json.loads((old/'dataset_manifest.json').read_text()); rows=manifest['chunks'];
for row in rows: row['path']=str((old/row['path']).resolve())
for name in ['slanted','chaos']:
 p=ROOT/f'output/lidar-review/dark_wall_candidates/{name}_background_review/manifest.json'; review=json.loads(p.read_text())
 for r in review['chunks']:
  i=r['chunk_index']; path=Path(r['path']); assert rows[i]['recording_id']==r['recording']; rows[i]['path']=str(path); rows[i]['sha256']=sha256_file(path)
  with np.load(path) as z: y=z['label']; rows[i]['labels']={'unimpacted':int((y==0).sum()),'smoke_impacted':int((y==1).sum()),'ignore':int((y==255).sum())}
arc6=json.loads((ROOT/'data/grandtour/training/arc6_labeled_main_v2/training_manifest.json').read_text())
for i,r in enumerate(arc6['chunks']):
 row=rows[16+i]; assert row['session_id']==arc6['session_id']; row['path']=r['path']; row['sha256']=sha256_file(Path(r['path'])); row['labels']=r['labels']
arc7=json.loads((ROOT/'output/lidar-review/arc7/sparse_smoke_candidates/reviewed_arc7/manifest.json').read_text())
for i,r in enumerate(arc7['chunks']):
 row=rows[23+i]; assert row['session_id']=='2024-11-18-17-31-36'; target=out/'chunks'/f'arc7_{i:03}.npz'
 with np.load(r['path']) as z:
  xyz=z['sensor_xyz']; intensity=z['intensity']; pt=z['point_time_ns']; ptr=z['frame_ptr']; ts=z['frame_time_ns']; fi=np.repeat(np.arange(len(ts)),np.diff(ptr)); valid=np.isfinite(xyz).all(axis=1)&np.isfinite(intensity)&np.isfinite((pt-ts[fi])*1e-9); lab=z['provisional_label'][valid]
 with np.load(row['path']) as z: arrays={k:z[k] for k in z.files}
 assert len(lab)==len(arrays['label']); assert np.array_equal(xyz[valid],arrays['xyz']); arrays['label']=lab.astype(np.uint8); np.savez_compressed(target,**arrays)
 row['path']=str(target); row['sha256']=sha256_file(target); row['labels']={'unimpacted':int((lab==0).sum()),'smoke_impacted':int((lab==1).sum()),'ignore':int((lab==255).sum())}; print('ARC7',i,flush=True)
manifest['sources']['reviewed_label_note']='Reviewed ARC6, ARC7, Slanted and Chaos labels, with ARC6 held out.'
(out/'dataset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n'); ds=UnifiedDataset(out/'dataset_manifest.json',verify_checksums=True)
oldplan=json.loads((ROOT/'artifacts/arc6-arc7-cross-session-20261220/arc7_train_arc6_test_v1/setup/split_single.json').read_text()); roles=copy.deepcopy(oldplan['roles']); excluded=copy.deepcopy(oldplan.get('excluded',[])); make_split(ds,out/'split_single.json',roles,excluded,'reviewed_car_arc7_train_arc6_test')
run=ROOT/'runs/reviewed_lp_batch_v1'; (run/'setup').mkdir(parents=True,exist_ok=True)
RECIPES['lp24']=(RECIPES['lp60'][0],RECIPES['lp60'][1],RECIPES['lp60'][2],.08,'')
for model in ['lp60','lp24']:
 path=config(run,out,model,20260920)
 for variant in ['normal','geometry']:
  text=path.read_text(); text=text.replace('context_voxel_points','geometry_context_voxel_points') if variant=='geometry' else text
  dest=run/'setup'/f'{model}-{variant}-20260920.toml'; dest.write_text(text); load_config(dest)
print('prepared',out,'configs',run/'setup',flush=True)
