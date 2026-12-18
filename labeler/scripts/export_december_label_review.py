"""Write registered PLY reviews with proposed labels and original point indices."""
import argparse
import json
from pathlib import Path
import numpy as np
from mcap.reader import make_reader
from smoke_labeler.bag import _custom_msg_cdr_arrays
from smoke_labeler.car import _sha256
from smoke_labeler.car_label import _load_trajectory
from smoke_labeler.car_registration import _OdomInterpolator

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording")
    parser.add_argument("--frames",nargs="+",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    base=Path("data/raw_car/prepared/labels")
    prepared=Path("data/raw_car/prepared/20261216_v1").resolve()
    pseudo=base/("dec2026_"+args.recording+"_pseudo_v1")
    layout=args.recording.split("_")[0]
    reference=prepared/"registration_v2"/layout/"reference"
    registration=prepared/"registration_v2"/layout/args.recording
    record=next(r for r in json.loads((prepared/"manifest.json").read_text())["recordings"] if r["id"]==args.recording)
    for source in record["source_files"]:
        if _sha256(Path(source["path"]))!=source["sha256"]:raise ValueError("Source changed")
    poses,motion,_=_load_trajectory(prepared,reference,args.recording,registration,0)
    odom=_OdomInterpolator(motion)
    with np.load(pseudo/"chunks"/(args.recording+".npz")) as z:
        labels=z["label"];ptr=z["frame_ptr"];times=z["frame_time_s"]
    args.output.mkdir(parents=True,exist_ok=False)
    frames=[]
    for src in record["source_files"]:
        with open(src["path"],"rb") as stream:
            for i,(_,_,msg) in enumerate(make_reader(stream,validate_crcs=True).iter_messages(topics=["/livox/lidar"])):
                if i not in args.frames:continue
                xyz,refl,tag,line,dt,t=_custom_msg_cdr_arrays(msg.data)
                if i not in poses:continue
                if len(xyz)!=ptr[i+1]-ptr[i] or t!=motion["frame_time_ns"][i]:raise ValueError("Frame mismatch")
                valid=np.isfinite(xyz).all(axis=1)&(np.linalg.norm(xyz,axis=1)>=.3)&(np.linalg.norm(xyz,axis=1)<=25)
                ids=np.flatnonzero(valid)
                pts=xyz[ids];delta=dt[ids]
                T=(poses[i]@np.linalg.inv(odom.pose(t)))@odom.poses(t+np.rint(delta*1e9).astype(np.int64))
                world=(np.einsum("nij,nj->ni",T[:,:3,:3],pts)+T[:,:3,3]).astype("<f4")
                lab=labels[ptr[i]+ids]
                rgb=np.zeros((len(ids),3),np.uint8)
                rgb[lab==0]=[80,180,110];rgb[lab==1]=[255,140,30];rgb[lab==255]=[140,150,165]
                dtype=[("x","<f4"),("y","<f4"),("z","<f4"),("red","u1"),("green","u1"),("blue","u1"),
                       ("label","u1"),("intensity","u1"),("source_point_index","<u4"),("frame_index","<u4")]
                data=np.empty(len(ids),dtype=dtype)
                for k,axis in enumerate(("x","y","z")):data[axis]=world[:,k]
                for k,axis in enumerate(("red","green","blue")):data[axis]=rgb[:,k]
                data["label"]=lab;data["intensity"]=refl[ids];data["source_point_index"]=ids;data["frame_index"]=i
                header=(f"ply\nformat binary_little_endian 1.0\nelement vertex {len(ids)}\n"
                        "property float x\nproperty float y\nproperty float z\n"
                        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
                        "property uchar label\nproperty uchar intensity\nproperty uint source_point_index\nproperty uint frame_index\nend_header\n")
                path=args.output/f"frame_{i:06}.ply"
                with path.open("wb") as f:f.write(header.encode());data.tofile(f)
                frames.append(dict(frame=i,time_ns=int(t),displayed=len(ids),labels={str(v):int((lab==v).sum()) for v in (0,1,255)},path=path.name))
    (args.output/"review.json").write_text(json.dumps(dict(recording=args.recording,frames=frames,
        pseudo_manifest_sha256=_sha256(pseudo/"dataset_manifest.json"),
        reference_sha256=_sha256(reference/"reference.npz"),trajectory_sha256=_sha256(registration/"trajectory.npz"),
        colors={"0":"green","1":"orange","255":"gray"}),indent=2)+"\n")
    print(args.recording,frames)
if __name__=="__main__":main()
