"""Export known-clean December drives with frame-level registration exclusions."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from mcap.reader import make_reader
from smoke_labeler.bag import _custom_msg_cdr_arrays
from smoke_labeler.car import _sha256
from smoke_labeler.unified_dataset import _metadata,_schema,_write_chunk
from smoke_labeler.provenance import write_run_provenance

def main():
    root=Path("data/raw_car/prepared/20261216_v1").resolve()
    output=Path("data/raw_car/prepared/labels/dec2026_clean_v1").resolve()
    if output.exists():raise FileExistsError(output)
    records=json.loads((root/"manifest.json").read_text())["recordings"]
    records=[r for r in records if r["role"]=="clean_control"]
    output.parent.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage=Path(tmp)/"dataset";stage.mkdir()
        write_run_provenance(stage,{"range_m":[.3,25],"excluded":"frames absent from accepted trajectory"},
                             {"prepared":str(root),"recordings":[r["id"] for r in records]})
        chunks=[]
        for rec in records:
            name=rec["id"]; reg=root/"registration_v2"/rec["layout"]/name
            with np.load(reg/"trajectory.npz") as p:
                accepted=set(p["frame_index"].tolist())
            with np.load(root/"recordings"/name/"motion.npz") as m:
                times=m["frame_time_ns"].copy()
                counts=m["frame_point_count"].copy()
            ptr=np.r_[0,np.cumsum(counts,dtype=np.int64)]
            n=int(ptr[-1])
            data=dict(xyz=np.empty((n,3),np.float32),intensity=np.empty(n,np.float32),
                      tag=np.empty(n,np.uint8),line=np.empty(n,np.uint8),
                      point_offset_s=np.empty(n,np.float32),label=np.full(n,255,np.uint8))
            frame=0
            for src in rec["source_files"]:
                path=Path(src["path"])
                if _sha256(path)!=src["sha256"]:raise ValueError(f"{name}: source changed")
                with path.open("rb") as stream:
                    for _,_,msg in make_reader(stream,validate_crcs=True).iter_messages(topics=["/livox/lidar"]):
                        xyz,refl,tag,line,dt,t=_custom_msg_cdr_arrays(msg.data)
                        if t!=times[frame] or len(xyz)!=counts[frame]:raise ValueError(f"{name}: frame mismatch")
                        sl=slice(ptr[frame],ptr[frame+1])
                        finite=np.isfinite(xyz).all(axis=1)
                        valid=finite&(np.linalg.norm(xyz,axis=1)>=.3)&(np.linalg.norm(xyz,axis=1)<=25.)
                        if frame in accepted:data["label"][sl][valid]=0
                        xyz[~finite]=0
                        data["xyz"][sl]=xyz;data["intensity"][sl]=refl;data["tag"][sl]=tag
                        data["line"][sl]=line;data["point_offset_s"][sl]=dt
                        frame+=1
            if frame!=len(times):raise ValueError(f"{name}: missing frames")
            data.update(frame_ptr=ptr,frame_index=np.repeat(np.arange(frame,dtype=np.int32),counts),
                        frame_time_s=(times-times[0]).astype(np.float64)*1e-9)
            chunk=_write_chunk(stage/"chunks"/f"{name}.npz",{**_metadata(root.name,"car_ros2",name,"clean_control"),**data})
            chunk.update(path=f"chunks/{name}.npz",recording_id=name,source_domain="car_ros2",
                         session_id=root.name,condition="clean_control",trajectory_sha256=_sha256(reg/"trajectory.npz"),
                         source_files=rec["source_files"])
            chunks.append(chunk)
            print(name,chunk["labels"],flush=True)
        schema=_schema();schema["arrays"]["source_domain"]="scalar string: car_ros2"
        schema["known_clean_policy"]="0 for finite returns in [0.3,25] m on accepted trajectory frames; 255 otherwise"
        document=dict(schema_version="1.0",status="complete",dataset_schema="dataset_schema.json",
                      label_quality="known_clean_subject_to_recording_assumption",
                      split_policy="unassigned; exclude reference frames and keep recordings together",
                      chunks=chunks,frames=sum(x["frames"] for x in chunks),points=sum(x["points"] for x in chunks),
                      labels={key:sum(x["labels"][key] for x in chunks) for key in ("unimpacted","smoke_impacted","ignore")})
        (stage/"dataset_schema.json").write_text(json.dumps(schema,indent=2)+"\n")
        (stage/"dataset_manifest.json").write_text(json.dumps(document,indent=2)+"\n")
        stage.rename(output)
if __name__=="__main__":main()
