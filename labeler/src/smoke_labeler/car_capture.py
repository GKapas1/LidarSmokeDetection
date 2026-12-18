"""Verify the reconstructed December car bags against the original streams."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
from mcap.reader import make_reader
from scipy.spatial.transform import Rotation


def _read_stream(path: Path) -> tuple[str, str, dict[str, int]]:
    messages = hashlib.sha256()
    counts: dict[str, int] = {}
    with path.open("rb") as stream:
        file_digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        reader = make_reader(stream, validate_crcs=True)
        for _, channel, message in reader.iter_messages(log_time_order=False):
            topic = channel.topic
            counts[topic] = counts.get(topic, 0) + 1
            if topic != "/tf_static":
                messages.update(struct.pack(
                    "<IIQQI", message.channel_id, message.sequence, message.log_time,
                    message.publish_time, len(message.data),
                ))
                messages.update(message.data)
    return file_digest, messages.hexdigest(), counts


def verify_repaired_bags(root: Path, original_root: Path, entries: list[dict]) -> dict:
    """Reproduce the repair manifest's digest of each unchanged message stream."""
    manifest_path = root / "manifest.json"
    manifest_bytes = manifest_path.read_bytes()
    manifest = json.loads(manifest_bytes)
    rows = {Path(row["derived"]).parent.name: row for row in manifest["bags"]}
    if len(rows) != len(manifest["bags"]) or rows.keys() != {entry["id"] for entry in entries}:
        raise ValueError("Repair manifest and session recording IDs differ")
    recordings = {}
    for entry in entries:
        name = entry["id"]
        row = rows[name]
        original = original_root / name / Path(row["original"]).name
        derived = root / name / Path(row["derived"]).name
        if sorted(derived.parent.glob("*.mcap")) != [derived]:
            raise ValueError(f"{name}: repaired bag files differ from repair manifest")
        print(f"Verifying original and repaired streams for {name}", flush=True)
        original_hash, original_digest, original_counts = _read_stream(original)
        derived_hash, derived_digest, derived_counts = _read_stream(derived)
        without_static = {topic: count for topic, count in derived_counts.items() if topic != "/tf_static"}
        if (original_digest != derived_digest or derived_digest != row["original_message_stream_sha256"]
                or original_counts != without_static or derived_counts != row["counts"]
                or sum(original_counts.values()) != row["original_message_count"]
                or derived_counts.get("/tf_static") != 1):
            raise ValueError(f"{name}: streams or topic counts differ from the repair manifest")
        recordings[name] = {
            "original_path": str(original), "original_file_sha256": original_hash,
            "repaired_path": str(derived), "repaired_file_sha256": derived_hash,
            "original_message_stream_sha256": original_digest, "topic_counts": derived_counts,
            "expected_raw_points": row["raw_points"], "expected_zero_range": row["zero_range"],
        }
    return {
        "status": "verified",
        "repair_manifest": str(manifest_path),
        "repair_manifest_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
        "nominal_mount": {key: manifest[key] for key in ("parent", "child", "translation_m", "rpy_deg")},
        "recordings": recordings,
    }


def check_prepared_capture(report: dict, integrity: dict) -> None:
    verified = integrity["recordings"][report["id"]]
    mount = integrity["nominal_mount"]
    expected_rotation = Rotation.from_euler("xyz", mount["rpy_deg"], degrees=True).as_matrix()
    actual_mount = np.asarray(report["T_base_lidar"])
    if (report["source_files"][0]["sha256"] != verified["repaired_file_sha256"]
            or report["topic_counts"] != verified["topic_counts"]
            or report["points"] != verified["expected_raw_points"]
            or report["zero_range_points"] != verified["expected_zero_range"]
            or not np.allclose(actual_mount[:3, :3], expected_rotation, atol=1e-8)
            or not np.allclose(actual_mount[:3, 3], mount["translation_m"], atol=1e-8)):
        raise ValueError(f"{report['id']}: decoded capture differs from the verified repair")
