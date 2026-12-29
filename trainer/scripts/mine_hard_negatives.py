"""Mine training-only background predictions into sparse per-frame weight sidecars."""
import argparse, hashlib, json, time
from pathlib import Path
import numpy as np
import torch
from smoke_trainer.data import UnifiedDataset, load_split_plan, iter_frames
from smoke_trainer.predict import SmokePredictor

def digest(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--manifest',required=True); p.add_argument('--split',required=True)
    p.add_argument('--bundle',action='append',required=True); p.add_argument('--output',required=True)
    p.add_argument('--device',default='auto'); p.add_argument('--max-frames',type=int)
    a=p.parse_args(); out=Path(a.output); out.mkdir(parents=True,exist_ok=True)
    ds=UnifiedDataset(a.manifest,verify_checksums=True); plan=load_split_plan(ds,a.split)
    models=[SmokePredictor.load(x,a.device) for x in a.bundle]
    meta={'manifest_sha256':digest(a.manifest),'split_sha256':digest(a.split),'bundles':[{'sha256':digest(x),'path':str(Path(x).resolve()),'threshold':m.threshold} for x,m in zip(a.bundle,models)], 'scheme':'background only: weight 4 for >=2 models above their threshold, 2 for exactly one; all others 1', 'status':'running','frames':0,'weight2':0,'weight4':0,'max_frames':a.max_frames}
    (out/'metadata.json').write_text(json.dumps(meta,indent=2))
    for frame in iter_frames(ds,plan,'train',max_frames=a.max_frames):
        votes=np.zeros(len(frame.label),dtype=np.uint8)
        for model in models:
            prob,valid=model.predict(frame)
            votes += (valid & (frame.label==0) & (prob>=model.threshold)).astype(np.uint8)
        ids=np.flatnonzero(votes).astype(np.uint32); weights=np.where(votes[ids]>=2,4,2).astype(np.uint8)
        dest=out/f'{frame.ref.chunk_index:03d}_{frame.ref.frame_index:06d}.npz'
        np.savez_compressed(dest,indices=ids,weights=weights,point_count=np.int64(len(votes)))
        meta['frames']+=1; meta['weight2']+=int((weights==2).sum()); meta['weight4']+=int((weights==4).sum())
        if meta['frames']%10==0:
            (out/'metadata.json').write_text(json.dumps(meta,indent=2)); print(meta['frames'],flush=True)
    meta['status']='complete'; (out/'metadata.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__': main()
