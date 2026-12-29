"""Prepare and run the reviewed smoke sampling and LP-feature study (no ARC6 evaluation)."""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from filelock import FileLock

from smoke_trainer.data import UnifiedDataset, frame_refs, load_split_plan, _compact_ranges
from smoke_trainer.schema import sha256_file

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA = ROOT / 'data/training/smoke_reviewed_split_arc6_test_20261223_v1'
ARC6 = '2024-11-18-17-13-09'
ARC7 = '2024-11-18-17-31-36'
ADAPTERS = {'base':'context_voxel_points', 'range':'context_range', 'density':'context_density',
            'contrast':'context_contrast', 'all':'context_all_features'}
LP = {'lp10r1':1, 'lp10r3':3}
PROTOCOLS = ('baseline', 'weighted', 'restricted')
SEEDS = (20260920, 20260921)
RESTRICTED = {'slanted_smoke', 'chaos_smoke', 'outside_smoke'}


def write_fixed(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_text(encoding='utf-8') != text:
        raise ValueError(f'Existing file differs: {path}. Choose a new output directory.')
    path.write_text(text, encoding='utf-8')


def study_split(dataset, original, path):
    """Reserve one distant-smoke interval and a two-second guard on each side."""
    outside = [c.index for c in dataset.chunks if c.recording_id == 'outside_smoke']
    if len(outside) != 1: raise ValueError('Expected exactly one outside_smoke chunk')
    index = outside[0]
    plan=json.loads(json.dumps(original))
    train = {r.frame_index for r in frame_refs(original,'train') if r.chunk_index == index}
    selection = set(range(120,160))
    if not selection <= train: raise ValueError('Outside holdout is not wholly eligible in source split')
    guard = (set(range(100,120)) | set(range(160,180))) & train
    kept = sorted(train - selection - guard)
    plan['roles']['train'] = [r for r in plan['roles']['train'] if r['chunk_index'] != index]
    plan['roles']['train'].append({'chunk_index':index,'ranges':_compact_ranges(kept)})
    plan['roles']['selection'].append({'chunk_index':index,'ranges':_compact_ranges(sorted(selection))})
    if guard: plan['excluded'].append({'chunk_index':index,'ranges':_compact_ranges(sorted(guard))})
    plan['protocol']='distance_study_outside_selection_120_160_guard20'
    plan['source_split_sha256']=original['split_sha256']
    plan.pop('split_sha256',None)
    plan.pop('summary',None)
    plan['split_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write_fixed(path,json.dumps(plan,indent=2)+'\n')
    return load_split_plan(dataset,path)


def outside_diagnostic_split(dataset, split, path):
    plan=json.loads(json.dumps(split))
    plan['roles']['selection']=[row for row in plan['roles']['selection']
                              if dataset.chunks[row['chunk_index']].recording_id == 'outside_smoke']
    if len(frame_refs(plan,'selection')) != 40: raise ValueError('Outside diagnostic must have 40 frames')
    plan['protocol']='outside_selection_diagnostic'
    plan['source_split_sha256']=split['split_sha256']
    plan.pop('split_sha256',None)
    plan['split_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    write_fixed(path,json.dumps(plan,indent=2)+'\n')
    load_split_plan(dataset,path)


def summarize(output):
    rows=[]
    for path in sorted(output.glob('*/selection_metrics.json')):
        name=path.parent.name
        report=json.loads(path.read_text(encoding='utf-8'))
        metrics=report['metrics']['overall']
        row={'run':name, 'best_epoch':report.get('best_epoch')}
        for key in ('average_precision','precision','recall','f1','false_positive_rate','threshold'):
            row['selection_'+key]=metrics.get(key)
        diagnostic=path.parent/'outside_selection_metrics.json'
        if diagnostic.exists():
            d=json.loads(diagnostic.read_text(encoding='utf-8'))['transfer_strata']
            for band in ('ge5m','ge8m'):
                sample=d['ge5m'] if band=='ge5m' else d['by_range']['ge8m']
                for key in ('positives','recall','false_positive_rate'):
                    row['outside_'+band+'_'+key]=sample.get(key)
        rows.append(row)
    if rows:
        # Every row has all columns even if a diagnostic was interrupted.
        fields=list(dict.fromkeys(k for row in rows for k in row))
        target=output/'selection_comparison.csv'; temp=output/'selection_comparison.partial.csv'
        with temp.open('w',encoding='utf-8',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=fields);writer.writeheader();writer.writerows(rows)
        temp.replace(target)


def build_restricted_dataset(dataset, original, destination):
    """Materialize an independently portable dataset with the same development/test targets."""
    train_rows = [r for r in original['roles']['train']
                  if dataset.chunks[r['chunk_index']].recording_id in RESTRICTED
                  or dataset.chunks[r['chunk_index']].session_id == ARC7]
    selected = {r['chunk_index'] for r in train_rows}
    for role in ('selection', 'calibration', 'test'):
        selected.update(r['chunk_index'] for r in original['roles'][role])
    indices = sorted(selected)
    mapping = {old: new for new, old in enumerate(indices)}
    destination.mkdir(parents=True, exist_ok=True)
    (destination/'chunks').mkdir(exist_ok=True)
    manifest = json.loads(json.dumps(dataset.raw_manifest))
    manifest['chunks'] = []
    manifest['description'] = ('Restricted smoke training: slanted, chaos, outside and ARC7; '
                               'same held-out development recordings and ARC6 test as reviewed dataset.')
    manifest['parent_manifest_sha256'] = dataset.manifest_sha256
    for old in indices:
        row = dict(dataset.raw_manifest['chunks'][old])
        source = dataset.chunks[old].path
        target = destination/'chunks'/source.name
        if not target.exists():
            # Copy via a temporary file so interruption never leaves an apparently complete chunk.
            tmp = target.with_suffix(target.suffix + '.partial')
            shutil.copyfile(source, tmp)
            os.replace(tmp, target)
        if sha256_file(target) != dataset.chunks[old].sha256:
            raise ValueError(f'Chunk checksum mismatch: {target}')
        row['path'] = 'chunks/' + source.name
        manifest['chunks'].append(row)
    manifest['frames'] = sum(r['frames'] for r in manifest['chunks'])
    manifest['points'] = sum(r['points'] for r in manifest['chunks'])
    manifest_path = destination/'dataset_manifest.json'
    write_fixed(manifest_path, json.dumps(manifest, indent=2)+'\n')
    subset = UnifiedDataset(manifest_path)
    def remap(rows):
        return [{'chunk_index':mapping[r['chunk_index']], 'ranges':r['ranges']}
                for r in rows if r['chunk_index'] in mapping]
    plan={'version':1, 'protocol':'restricted_smoke_train_same_development_and_test',
          'manifest_sha256':subset.manifest_sha256, 'source_split_sha256':original['split_sha256'],
          'chunks':[{'index':i, 'sha256':c.sha256} for i,c in enumerate(subset.chunks)],
          'roles':{'train':remap(train_rows), **{role:remap(original['roles'][role])
                  for role in ('selection','calibration','test')}},
          'excluded':remap(original['excluded'])}
    plan['split_sha256']=hashlib.sha256(json.dumps(plan,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    split_path=destination/'split_single.json'
    write_fixed(split_path,json.dumps(plan,indent=2)+'\n')
    return subset, load_split_plan(subset,split_path), split_path


def verify(dataset, split):
    for role in ('train','selection','calibration','test'):
        refs = frame_refs(split, role)
        if not refs: raise ValueError(f'{role} is empty')
        sessions = {dataset.chunks[r.chunk_index].session_id for r in refs}
        if role == 'test' and sessions != {ARC6}: raise ValueError('Test must contain only ARC6')
        if role != 'test' and ARC6 in sessions: raise ValueError('ARC6 leaked into development')
    if ARC7 not in {dataset.chunks[r.chunk_index].session_id for r in frame_refs(split,'train')}:
        raise ValueError('ARC7 missing from training')


def config(data, split_path, output, protocol, lp, feature, seed):
    model = f'''[model]
name = "context_local_pointnet"
adapter = {json.dumps(ADAPTERS[feature])}
point_widths = [64, 128]
head_widths = [64]
context_radius_voxels = {LP[lp]}

[data]
manifest = {json.dumps(str(data / 'dataset_manifest.json'))}
split = {json.dumps(str(split_path))}
verify_checksums = false
point_validity = "finite_nonzero_xyz_and_intensity"
voxel_size_m = 0.1

[training]
seed = {seed}
device = "cuda"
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
'''
    if protocol != 'baseline':
        car_smoke, clean = (.8,.1) if protocol == 'weighted' else (.9,0.0)
        model += f'\n[training.sampling_profile]\ncar_smoke = {car_smoke}\ncar_clean = {clean}\ngrandtour = 0.1\noutside_smoke_multiplier = {2.0 if protocol == "weighted" else 1.0}\n'
    model += f'\n[output]\nroot = {json.dumps(str(output))}\n'
    return model


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path, default=ROOT/'runs/distance_feature_study_v2')
    p.add_argument('--restricted-data', type=Path, default=None)
    p.add_argument('--phase', choices=('prepare','train'), default='prepare')
    p.add_argument('--protocols', nargs='+', choices=PROTOCOLS, default=list(PROTOCOLS))
    p.add_argument('--lp', nargs='+', choices=tuple(LP), default=list(LP))
    p.add_argument('--features', nargs='+', choices=tuple(ADAPTERS), default=list(ADAPTERS))
    p.add_argument('--seeds', nargs='+', type=int, default=list(SEEDS))
    p.add_argument('--skip-checksums', action='store_true')
    args=p.parse_args()
    for attr in ('protocols','lp','features','seeds'):
        x=getattr(args,attr)
        if len(x)!=len(set(x)): p.error(f'duplicate {attr}')
    if any(s<0 or s>=2**32 for s in args.seeds): p.error('seeds must be unsigned 32-bit integers')
    if args.phase == 'train':
        import torch
        if not torch.cuda.is_available(): p.error('CUDA is unavailable; run the Windows GPU setup first')
    data=args.data.expanduser().resolve(); output=args.output.expanduser().resolve()
    print('Verifying reviewed dataset...', flush=True)
    dataset=UnifiedDataset(data/'dataset_manifest.json',verify_checksums=not args.skip_checksums)
    source_path=data/'split_single.json'; source=load_split_plan(dataset,source_path); verify(dataset,source)
    output.mkdir(parents=True,exist_ok=True)
    with FileLock(output/'.study.lock',timeout=0):
        orig_path=output/'study_split_single.json'
        orig=study_split(dataset,source,orig_path); verify(dataset,orig)
        restricted_root = (args.restricted_data or data.parent/'smoke_restricted_arc6_test_v2').expanduser().resolve()
        if restricted_root == data: raise ValueError('Restricted dataset destination must differ from source')
        subset, restricted, split_path=build_restricted_dataset(dataset,orig,restricted_root); verify(subset,restricted)
        expected=RESTRICTED | {c.recording_id for c in dataset.chunks if c.session_id==ARC7}
        found={subset.chunks[r.chunk_index].recording_id for r in frame_refs(restricted,'train')}
        if found!=expected: raise ValueError(f'Unexpected restricted training recordings: {found ^ expected}')
        outside_diagnostic_split(dataset,orig,output/'outside_selection_split.json')
        outside_diagnostic_split(subset,restricted,restricted_root/'outside_selection_split.json')
        jobs=[]
        for protocol in args.protocols:
            for lp in args.lp:
                for feature in args.features:
                    for seed in args.seeds:
                        name=f'{protocol}-{lp}-{feature}-{seed}'
                        cfg=output/'setup'/f'{name}.toml'
                        write_fixed(cfg,config(restricted_root if protocol=='restricted' else data,split_path if protocol=='restricted' else orig_path,output,protocol,lp,feature,seed))
                        jobs.append((name,cfg))
        write_fixed(output/'dataset_binding.json',json.dumps({'manifest_sha256':dataset.manifest_sha256,
             'source_split_sha256':source['split_sha256'], 'study_split_sha256':orig['split_sha256'], 'restricted_manifest_sha256':subset.manifest_sha256, 'restricted_split_sha256':restricted['split_sha256']},indent=2)+'\n')
        print(f'Prepared {len(jobs)} jobs. Restricted training frames: {len(frame_refs(restricted,"train"))}. Output: {output}',flush=True)
        if args.phase=='prepare': return
        for number,(name,cfg) in enumerate(jobs,1):
            directory=output/name; bundle=directory/'bundle.pt'
            if not bundle.exists() and directory.exists() and not ((directory/'last.pt').is_file() and (directory/'history.json').is_file()):
                raise RuntimeError(f'Incomplete run without a checkpoint: {directory}; move it before retrying')
            if not bundle.exists():
                target=['--resume-run',str(directory)] if directory.exists() else ['--run-name',name]
                print(f'[{number}/{len(jobs)}] training {name}',flush=True)
                subprocess.run([sys.executable,'-u','-m','smoke_trainer.cli','train','--config',str(cfg),*target],cwd=ROOT,check=True)
            else:
                print(f'[{number}/{len(jobs)}] already trained: {name}',flush=True)
            report=directory/'outside_selection_metrics.json'
            if not report.exists():
                is_subset=name.startswith('restricted-')
                diagnostic=restricted_root/'outside_selection_split.json' if is_subset else output/'outside_selection_split.json'
                manifest=(restricted_root if is_subset else data)/'dataset_manifest.json'
                partial=directory/'outside_selection_metrics.partial.json'
                print('Evaluating held-out outside selection by range',flush=True)
                subprocess.run([sys.executable,'-u','-m','smoke_trainer.cli','evaluate','--bundle',str(bundle),
                                '--manifest',str(manifest),'--split',str(diagnostic),'--partition','selection',
                                '--transfer-strata','--device','cuda','--output',str(partial)],cwd=ROOT,check=True,
                                stdout=subprocess.DEVNULL)
                partial.replace(report)
            summarize(output)
        print('Training complete. ARC6 has not been evaluated.',flush=True)

if __name__=='__main__': main()
