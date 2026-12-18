"""Export registered per-return evidence for reviewing December smoke recordings."""
import argparse
import json
from pathlib import Path
import numpy as np
from mcap.reader import make_reader
from scipy.spatial import cKDTree
from smoke_labeler.bag import _custom_msg_cdr_arrays
from smoke_labeler.car import _sha256
from smoke_labeler.car_label import _load_trajectory
from smoke_labeler.car_registration import _OdomInterpolator
from smoke_labeler.car_ray_review import query_directional_ranges

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("--frames",nargs="+",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    prepared=Path("data/raw_car/prepared/20261216_v1").resolve()
    layout=args.recording.split("_")[0]
    reg=prepared/"registration_v2"/layout/args.recording
    ref=prepared/"registration_v2"/layout/"reference"
    rec=next(r for r in json.loads((prepared/"manifest.json").read_text())["recordings"] if r["id"]==args.recording)
    for src in rec["source_files"]:
        if _sha256(Path(src["path"]))!=src["sha256"]:raise ValueError("Source changed")
    poses,motion,_=_load_trajectory(prepared,ref,args.recording,reg,0)
    odom=_OdomInterpolator(motion)
    xyzmap=np.load(ref/"reference.npz")["xyz"]
    tree=cKDTree(xyzmap)
    args.output.mkdir(parents=True,exist_ok=False)
    rows=[]
    for src in rec["source_files"]:
        with open(src["path"],"rb") as stream:
            for i,(_,_,msg) in enumerate(make_reader(stream,validate_crcs=True).iter_messages(topics=["/livox/lidar"])):
                if i not in args.frames:continue
                xyz,refl,tag,line,offset,t=_custom_msg_cdr_arrays(msg.data)
                valid=np.isfinite(xyz).all(axis=1)&(np.linalg.norm(xyz,axis=1)>=.3)&(np.linalg.norm(xyz,axis=1)<=25)
                idx=np.flatnonzero(valid)
                if i not in poses:
                    rows.append({"frame":i,"status":"no accepted pose"});continue
                points=xyz[idx];dt=offset[idx]
                matrices=(poses[i]@np.linalg.inv(odom.pose(t)))@odom.poses(t+np.rint(dt*1e9).astype(np.int64))
                origin=matrices[:,:3,3]
                world=np.einsum("nij,nj->ni",matrices[:,:3,:3],points)+origin
                distance=tree.query(world)[0]
                residual=np.full(len(idx),np.nan)
                for half in np.array_split(np.argsort(dt),2):
                    center=origin[half].mean(axis=0)
                    if np.linalg.norm(origin[half]-center,axis=1).max()<=.06:
                        residual[half]=query_directional_ranges(xyzmap,world[half],center)[1]
                candidate=(distance>=.35)&(residual<=-.60)
                near=(distance<=.10)&(np.abs(residual)<=.15)
                np.savez_compressed(args.output/f"frame_{i:06}.npz",source_point_index=idx.astype(np.int32),
                    xyz_sensor=points,xyz_map=world.astype(np.float32),reflectivity=refl[idx],tag=tag[idx],line=line[idx],
                    point_offset_s=dt,nearest_map_m=distance.astype(np.float32),directional_residual_m=residual.astype(np.float32),
                    geometry_candidate=candidate,near_reference=near,frame_time_ns=np.array(t,dtype=np.int64))
                rows.append(dict(frame=i,valid=len(idx),direction_supported=int(np.isfinite(residual).sum()),
                    geometry_candidates=int(candidate.sum()),weak_candidates=int((candidate&(refl[idx]<=5)).sum()),
                    bright_candidates=int((candidate&(refl[idx]>5)).sum()),
                    candidate_ge5m=int((candidate&(np.linalg.norm(points,axis=1)>=5)).sum())))
    (args.output/"review.json").write_text(json.dumps({"recording":args.recording,"reference_sha256":_sha256(ref/"reference.npz"),
        "trajectory_sha256":_sha256(reg/"trajectory.npz"),"frames":rows,
        "interpretation":"Geometry proposals for review. No manual labels."},indent=2)+"\n")
    print(args.recording,rows,flush=True)
if __name__=="__main__":main()
