"""Create a portable car + ARC6 training / ARC7 test release from local data."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import zipfile

import numpy as np

from run_corrected_comparison import WINDOW, matched_split, write_split
from smoke_trainer.data import ROLES, UnifiedDataset, frame_refs, load_split_plan
from smoke_trainer.schema import sha256_file, validate_chunk

REPO = Path(__file__).resolve().parents[2]
ARC6 = '2024-11-18-17-13-09'
ARC7 = '2024-11-18-17-31-36'


def dump(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n', encoding='utf-8')


def copy_chunks(dataset, destination, rows):
    for chunk, row in zip(dataset.chunks, dataset.raw_manifest['chunks']):
        target = destination / f'{len(rows):03d}_{chunk.path.name}'
        shutil.copyfile(chunk.path, target)
        digest = sha256_file(target)
        if digest != chunk.sha256:
            raise ValueError(f'Checksum mismatch: {chunk.path}')
        result = deepcopy(row)
        result['path'] = f'chunks/{target.name}'
        rows.append(result)


def convert_arc7(source, destination, rows):
    manifest_path = source / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest['session_id'] != ARC7 or sum(c['frames'] for c in manifest['chunks']) != 2060:
        raise ValueError('ARC7 source manifest does not describe the accepted session')
    dropped = 0
    for number, item in enumerate(manifest['chunks']):
        path = source / item['file']
        if sha256_file(path) != item['sha256']:
            raise ValueError(f'ARC7 checksum mismatch: {path}')
        with np.load(path, allow_pickle=False) as z:
            ptr = z['frame_ptr']
            timestamps = z['frame_time_ns'].astype(np.int64)
            xyz = z['sensor_xyz']
            intensity = z['intensity']
            point_times = z['point_time_ns'].astype(np.int64)
            frame_idx = np.repeat(np.arange(len(timestamps), dtype=np.int32), np.diff(ptr))
            offsets = ((point_times - timestamps[frame_idx]) * 1e-9).astype(np.float32)
            valid = np.isfinite(xyz).all(axis=1) & np.isfinite(intensity) & np.isfinite(offsets)
            if np.any((~valid) & (z['provisional_label'] != 255)):
                raise ValueError(f'Invalid supervised point in {path}')
            dropped += int((~valid).sum())
            n_per_frame = np.bincount(frame_idx[valid], minlength=len(timestamps))
            arrays = {
                'schema_version': np.array('1.0'), 'session_id': np.array(ARC7),
                'source_domain': np.array('grandtour_ros1'), 'recording_id': np.array(f'arc7_chunk_{number:03d}'),
                'condition': np.array('smoke'), 'xyz': xyz[valid].astype(np.float32),
                'intensity': intensity[valid].astype(np.float32), 'tag': z['tag'][valid].astype(np.uint8),
                'line': z['line'][valid].astype(np.uint8), 'point_offset_s': offsets[valid],
                'label': z['provisional_label'][valid].astype(np.uint8), 'frame_index': frame_idx[valid],
                'frame_ptr': np.r_[0, np.cumsum(n_per_frame, dtype=np.int64)],
                'frame_time_s': (timestamps - timestamps[0]).astype(np.float64) * 1e-9,
            }
        validate_chunk(arrays, path)
        target = destination / f'{len(rows):03d}_arc7_chunk_{number:03d}.npz'
        np.savez_compressed(target, **arrays)
        labels = arrays['label']
        rows.append(dict(path=f'chunks/{target.name}', sha256=sha256_file(target), frames=len(timestamps),
                         points=len(labels), source_domain='grandtour_ros1', session_id=ARC7,
                         recording_id=f'arc7_chunk_{number:03d}', condition='smoke',
                         labels={'unimpacted': int((labels == 0).sum()), 'smoke_impacted': int((labels == 1).sum()),
                                 'ignore': int((labels == 255).sum())}, source_sha256=item['sha256']))
        print(f'Converted ARC7 chunk {number + 1}/{len(manifest["chunks"])}', flush=True)
    return {'manifest_sha256': sha256_file(manifest_path), 'invalid_unknown_points_dropped': dropped,
            'label_provenance': manifest['status']}


def make_split(dataset, path, roles, excluded, protocol):
    plan = {'version': 1, 'protocol': protocol,
            'chunks': [{'index': c.index, 'sha256': c.sha256} for c in dataset.chunks],
            'roles': roles, 'excluded': excluded}
    write_split(dataset, plan, path)
    return load_split_plan(dataset, path)


def prepare(car_root, arc7_root, output):
    if output.exists():
        raise FileExistsError(f'Output already exists: {output}')
    car = UnifiedDataset(car_root / 'dataset_manifest.json', verify_checksums=True)
    car_plan = load_split_plan(car, car_root / 'split.json')
    arc6 = UnifiedDataset(car_root / 'arc6/dataset_manifest.json', verify_checksums=True)
    if any(c.source_domain != 'car_ros2' for c in car.chunks):
        raise ValueError('Car release must contain only car recordings')
    if not arc6.chunks or any(c.session_id != ARC6 for c in arc6.chunks):
        raise ValueError('ARC6 chunks have an unexpected identity')
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.arc6-arc7-', dir=output.parent) as temp:
        stage = Path(temp) / output.name
        chunks = stage / 'chunks'
        chunks.mkdir(parents=True)
        rows = []
        copy_chunks(car, chunks, rows)
        arc6_start = len(rows)
        copy_chunks(arc6, chunks, rows)
        arc7_start = len(rows)
        provenance = convert_arc7(arc7_root, chunks, rows)
        dump(stage/'dataset_manifest.json', {'schema_version':'1.0','status':'complete','chunks':rows,
             'frames':sum(row['frames'] for row in rows),'points':sum(row['points'] for row in rows),
             'sources':{'car_manifest_sha256':car.manifest_sha256,'car_split_sha256':car_plan['split_sha256'],
                        'arc6_manifest_sha256':arc6.manifest_sha256,'arc7':provenance}})
        dataset = UnifiedDataset(stage/'dataset_manifest.json', verify_checksums=True)
        roles = deepcopy(car_plan['roles'])
        excluded = deepcopy(car_plan.get('excluded', []))
        roles['train'].extend({'chunk_index':i,'ranges':[[0,dataset.chunks[i].frames]]} for i in range(arc6_start,arc7_start))
        roles['test'].extend({'chunk_index':i,'ranges':[[0,dataset.chunks[i].frames]]} for i in range(arc7_start,len(rows)))
        full = make_split(dataset,stage/'split_gt.json',roles,excluded,'car_v6_arc6_train_arc7_test')
        matched_split(dataset,full,stage/'split_single.json')
        for model in ('gt','single'):
            original=load_split_plan(dataset,stage/f'split_{model}.json')
            for label,domain in (('car','car_ros2'),('arc7','grandtour_ros1')):
                specific=deepcopy(original['roles'])
                removed=[r for r in specific['test'] if dataset.chunks[r['chunk_index']].source_domain != domain]
                specific['test']=[r for r in specific['test'] if dataset.chunks[r['chunk_index']].source_domain == domain]
                make_split(dataset,stage/f'split_{model}_{label}_test.json',specific,
                           deepcopy(original.get('excluded',[]))+removed,f'{model}_{label}_test')
        for role in ROLES:
            for ref in frame_refs(full,role):
                c=dataset.chunks[ref.chunk_index]
                if c.session_id==ARC6 and role!='train' or c.session_id==ARC7 and role!='test':
                    raise ValueError(f'Cross-session split violation: {c.session_id} in {role}')
        shutil.copyfile(arc7_root/'manifest.json',stage/'arc7_source_manifest.json')
        print('Prepared',len(rows),'chunks; ARC6 train, ARC7 test',flush=True)
        stage.rename(output)
    # Re-open after relocation to verify relative paths and split binding.
    final=UnifiedDataset(output/'dataset_manifest.json',verify_checksums=True)
    for name in ('gt','single','gt_car_test','single_car_test','gt_arc7_test','single_arc7_test'):
        load_split_plan(final,output/f'split_{name}.json')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--car-release',type=Path,default=REPO/'data/training/car_dec2026_v6')
    parser.add_argument('--arc7',type=Path,default=REPO/'data/grandtour/prepared/arc7_final_labeled_v1')
    parser.add_argument('--output',type=Path,default=REPO/'data/training/arc6_train_arc7_test_v1')
    parser.add_argument('--zip',action='store_true',help='create a Windows transfer zip next to the release')
    args=parser.parse_args()
    prepare(args.car_release.resolve(),args.arc7.resolve(),args.output.resolve())
    if args.zip:
        archive=args.output.resolve().with_suffix('.zip')
        if archive.exists(): raise FileExistsError(archive)
        with zipfile.ZipFile(archive,'x',compression=zipfile.ZIP_STORED,allowZip64=True) as z:
            for path in sorted(args.output.resolve().rglob('*')):
                if path.is_file(): z.write(path,path.relative_to(args.output.resolve().parent))
        print('Transfer archive:',archive,flush=True)

if __name__=='__main__':
    main()
