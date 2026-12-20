"""Train comparable Livox models with ARC6 in training and ARC7 held out."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import re
import subprocess
import sys

from filelock import FileLock
import torch

from prepare_all_car_options import MODELS
from run_corrected_comparison import write_fixed
from smoke_trainer.data import UnifiedDataset, frame_refs, load_split_plan, temporal_target_refs
from smoke_trainer.schema import sha256_file

REPO = Path(__file__).resolve().parents[2]
WINDOW = {'history_length': 5, 'maximum_time_gap_s': .25}
RECIPES = {
    'l1': (*MODELS['l1'], .10, ''),
    'g1': (*MODELS['g1'], .10, ''),
    'gt': (*MODELS['gt'], .10, ''),
    'lp60': ('context_local_pointnet', 'context_voxel_points', MODELS['voxel'][2], .20, ''),
    'lp12': ('context_local_pointnet', 'context_voxel_points', MODELS['voxel'][2], .12, 'context_radius_voxels = 2\n'),
}


def verify_release(root):
    dataset=UnifiedDataset(root/'dataset_manifest.json',verify_checksums=True)
    plans={name:load_split_plan(dataset,root/f'split_{name}.json') for name in
           ('gt','single','gt_car_test','single_car_test','gt_arc7_test','single_arc7_test')}
    gt=plans['gt']
    for role in gt['roles']:
        for ref in frame_refs(gt,role):
            c=dataset.chunks[ref.chunk_index]
            if c.session_id=='2024-11-18-17-13-09' and role!='train':raise ValueError('ARC6 must be training-only')
            if c.session_id=='2024-11-18-17-31-36' and role!='test':raise ValueError('ARC7 must be test-only')
    for role in gt['roles']:
        if set(temporal_target_refs(dataset,gt,role,**WINDOW)) != set(frame_refs(plans['single'],role)):
            raise ValueError(f'Single-scan and GT targets differ in {role}')
    for name in ('car','arc7'):
        targets=set(temporal_target_refs(dataset,plans[f'gt_{name}_test'],'test',**WINDOW))
        if targets!=set(frame_refs(plans[f'single_{name}_test'],'test')):
            raise ValueError(f'{name} test targets differ between model families')
        expected='car_ros2' if name=='car' else '2024-11-18-17-31-36'
        if not targets or any((dataset.chunks[r.chunk_index].source_domain if name=='car' else dataset.chunks[r.chunk_index].session_id)!=expected for r in targets):
            raise ValueError(f'{name} test membership is invalid')
        print(f'{name}: {len(targets)} matched test frames',flush=True)
    print('Release verified:',dataset.manifest_sha256,flush=True)
    return dataset,plans


def config(root,data_root,model,seed):
    name,adapter,parameters,voxel,extra=RECIPES[model]
    split='gt' if model=='gt' else 'single'
    text=f'[model]\nname = {json.dumps(name)}\nadapter = {json.dumps(adapter)}\n{parameters}\n{extra}\n'
    sections={'data':{'manifest':str(data_root/'dataset_manifest.json'),'split':str(data_root/f'split_{split}.json'),
                      'verify_checksums':True,'point_validity':'finite_nonzero_xyz_and_intensity',
                      'voxel_size_m':voxel,**WINDOW},
              'training':{'seed':seed,'device':'cuda','epochs':30,'learning_rate':.001,'weight_decay':.0001,
                          'positive_weight':8.0,'patience':5,'max_hours':4.0,'max_optimizer_steps_per_epoch':1400,
                          'yaw_augmentation_deg':180.0,'pitch_augmentation_deg':0.0,'roll_augmentation_deg':0.0,
                          'frame_sampling':'interleaved'},'output':{'root':str(root)}}
    for section,values in sections.items():
        text+=f'[{section}]\n'+''.join(f'{key} = {json.dumps(value)}\n' for key,value in values.items())+'\n'
    path=root/'setup'/f'{model}-{seed}.toml'
    write_fixed(path,text)
    return path


def run(root,data,models,seeds,device,phase):
    root.mkdir(parents=True,exist_ok=True)
    (root/'setup').mkdir(exist_ok=True)
    with FileLock(root/'.study.lock',timeout=0):
        dataset,plans=verify_release(data)
        jobs=[(model,seed,config(root,data,model,seed)) for model in models for seed in seeds]
        if phase=='prepare':return
        cli=[sys.executable,'-m','smoke_trainer.cli']
        if phase in ('train','all'):
            for model,seed,cfg in jobs:
                name=f'{model}-{seed}';directory=root/name;bundle=directory/'bundle.pt'
                if not bundle.exists():
                    if directory.exists() and not (directory/'last.pt').is_file():
                        raise RuntimeError(f'No checkpoint in {directory}; move the incomplete directory before retrying')
                    target=['--resume-run',str(directory)] if directory.exists() else ['--run-name',name]
                    subprocess.run([*cli,'train','--config',str(cfg),'--device',device,*target],cwd=REPO,check=True)
        if phase in ('evaluate','all'):
            frozen={}
            for model,seed,_ in jobs:
                name=f'{model}-{seed}';bundle=root/name/'bundle.pt'
                if not bundle.is_file():raise FileNotFoundError(f'Train all selected models first: {bundle}')
                b=torch.load(bundle,map_location='cpu',weights_only=False)
                split=plans['gt' if model=='gt' else 'single']
                if b['manifest_sha256']!=dataset.manifest_sha256 or b['split_sha256']!=split['split_sha256']:
                    raise ValueError(f'Bundle is bound to another dataset or split: {bundle}')
                frozen[name]={'bundle_sha256':sha256_file(bundle),'threshold':float(b['threshold']),
                              'threshold_rule':'F1 chosen on car selection after calibration on car calibration'}
            frozen_path=root/'frozen_operating_points.json'
            payload={'dataset_manifest_sha256':dataset.manifest_sha256,'models':frozen}
            write_fixed(frozen_path,json.dumps(payload,indent=2)+'\n')
            for model,seed,_ in jobs:
                name=f'{model}-{seed}';directory=root/name;bundle=directory/'bundle.pt'
                split='gt' if model=='gt' else 'single'
                for test in ('car','arc7'):
                    target=directory/f'{test}_test_metrics.json'
                    if not target.exists():
                        temporary=directory/f'{test}_test_metrics.partial.json'
                        subprocess.run([*cli,'evaluate','--bundle',str(bundle),'--manifest',str(data/'dataset_manifest.json'),
                                        '--split',str(data/f'split_{split}_{test}_test.json'),'--partition','test',
                                        '--output',str(temporary),'--device',device],cwd=REPO,check=True)
                        temporary.replace(target)
            rows=[]
            for model,seed,_ in jobs:
                name=f'{model}-{seed}'
                for test in ('car','arc7'):
                    report=json.loads((root/name/f'{test}_test_metrics.json').read_text(encoding='utf-8'))
                    metric=report['metrics']['overall']
                    rows.append({'model':model,'seed':seed,'test':test,'frames':report['frames'],
                                 **{k:metric[k] for k in ('points','positives','threshold','average_precision','precision','recall','f1','false_positive_rate','true_positive','false_positive','true_negative','false_negative')}})
            temporary=root/'comparison.partial.csv'
            with temporary.open('w',encoding='utf-8',newline='') as stream:
                writer=csv.DictWriter(stream,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
            temporary.replace(root/'comparison.csv')
            print('Saved comparison:',root/'comparison.csv',flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data',type=Path,default=REPO/'data/training/arc6_train_arc7_test_v1')
    parser.add_argument('--output',type=Path,default=REPO/'runs/arc6_train_arc7_test_v1')
    parser.add_argument('--models',nargs='+',choices=tuple(RECIPES),default=list(RECIPES))
    parser.add_argument('--seeds',nargs='+',type=int,default=[20260920])
    parser.add_argument('--device',choices=('cuda','cpu'),default='cuda')
    parser.add_argument('--phase',choices=('prepare','train','evaluate','all'),default='all')
    args=parser.parse_args()
    if len(set(args.models))!=len(args.models) or len(set(args.seeds))!=len(args.seeds) or any(s<0 or s>=2**32 for s in args.seeds):
        parser.error('Models and unsigned 32-bit seeds must be distinct')
    if args.phase!='prepare' and args.device=='cuda' and not torch.cuda.is_available():parser.error('CUDA unavailable')
    run(args.output.resolve(),args.data.resolve(),args.models,args.seeds,args.device,args.phase)

if __name__=='__main__':
    main()
