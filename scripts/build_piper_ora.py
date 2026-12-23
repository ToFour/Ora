"""Bake a calibrated dual PiPER station into Ora coordinates, offline."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
from scipy.spatial.transform import Rotation

from ora.robot.piper import PIPER_URDF, origin, transform

# Standard PiPER finger mesh ends at +135.8 mm in gripper_base.
# Ora YAM Box grasp_site sits 12.1 mm behind the fingertip midpoint along local +Z.
PIPER_TIP_Z_M = 0.1358
YAM_TIP_TO_TCP_M = 0.0121


def write_pose(node, pose):
    def values(row):
        return " ".join(str(float(x)) for x in row)

    node.set("xyz", values(pose[:3, 3]))
    node.set("rpy", values(Rotation.from_matrix(pose[:3, :3]).as_euler("xyz")))


def build(source, output=PIPER_URDF, *, level_mount_mm=None):
    if source.resolve() == output.resolve():
        raise ValueError("Keep the station calibration separate from the generated model")
    if level_mount_mm is not None:
        if output.resolve() == PIPER_URDF.resolve():
            raise ValueError("Use a separate candidate path to evaluate the measured mounts")
        if not np.isfinite(level_mount_mm) or level_mount_mm < 0:
            raise ValueError("Expected a nonnegative mounting height in millimetres")
    raw = source.read_bytes()
    root = ET.fromstring(raw)
    if root.find("./link[@name='piper_table']") is not None or root.get("name") == "piper_ora":
        raise ValueError("Expected an unconverted table-frame URDF")
    root.set("name", "piper_ora")
    # Preserve the fixed tool and camera frames when importing the URDF in MuJoCo.
    ET.SubElement(ET.SubElement(root, "mujoco"), "compiler", fusestatic="false")
    joints = {j.get("name"): j for j in root.findall("joint")}
    sides = ("left", "right")
    if level_mount_mm is not None:
        # The physical mounting faces are parallel to the tabletop. Preserve XY
        # and heading in the original table frame before changing world basis.
        for side in sides:
            mount = joints[f"{side}_mount"]
            if mount.get("type") != "fixed" or mount.find("parent").get("link") != "world":
                raise ValueError("Expected a fixed world-to-base mount")
            pose = origin(mount)
            yaw = np.arctan2(pose[1, 0], pose[0, 0])
            pose[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
            pose[2, 3] = level_mount_mm / 1000
            write_pose(mount.find("origin"), pose)
    center = np.mean([origin(joints[f"{s}_mount"])[:3, 3] for s in sides], axis=0)
    world_from_table = transform([0, 0, 0, 0, 0, -np.pi / 2])
    # Align the base midpoint in XY only. The calibrated tabletop is table Z=0.
    world_from_table[:2, 3] = [0.2525, 0] - world_from_table[:2, :3] @ center
    world_from_table[2, 3] = 0.780
    # Change the world basis for every root attachment, including the head camera.
    for joint in joints.values():
        if joint.find("parent").get("link") == "world":
            write_pose(joint.find("origin"), world_from_table @ origin(joint))

    native_from_ora_tcp = transform([0, 0, 0, 0, 0, -np.pi / 2])
    for side in sides:
        tcp = joints[f"{side}_calibrated_tcp_mount"]
        # Keep the station's per-arm lateral calibration and the existing grasp axes.
        pose = origin(tcp) @ native_from_ora_tcp
        pose[2, 3] = PIPER_TIP_Z_M - YAM_TIP_TO_TCP_M
        write_pose(tcp.find("origin"), pose)

    # Retain the physical plane for clearance checks. No motion chain traverses it.
    ET.SubElement(root, "link", name="piper_table")
    table = ET.SubElement(root, "joint", name="piper_table_mount", type="fixed")
    ET.SubElement(table, "parent", link="world")
    ET.SubElement(table, "child", link="piper_table")
    write_pose(ET.SubElement(table, "origin"), world_from_table)
    root.insert(0, ET.Comment(" world = Ora (m), calibrated_tcp = Ora grasp axes, piper_table = original world "))
    ET.indent(root, space="  ")
    model = ET.tostring(root, encoding="utf-8", xml_declaration=True) + b"\n"
    extrinsics = {
        "source_sha256": hashlib.sha256(raw).hexdigest(),
        "urdf_sha256": hashlib.sha256(model).hexdigest(),
        "world": "Ora yam_box, +X forward, +Y left, +Z up",
        "units": "metres, homogeneous column vectors",
        "T_parent_from_child": {
            j.find("child").get("link"): {"parent": j.find("parent").get("link"), "matrix": origin(j).tolist()}
            for j in root.findall("joint")
            if j.get("type") == "fixed"
        },
    }
    if level_mount_mm is not None:
        extrinsics["offline_candidate"] = {"level_mount_mm_above_table": level_mount_mm}
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(model)
    output.with_suffix(".extrinsics.json").write_text(json.dumps(extrinsics, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Active dual_piper_calibrated.urdf")
    parser.add_argument("--candidate-dir", type=Path, help="Create a separate offline model with local meshes")
    parser.add_argument("--level-mount-mm", type=float, help="Height of both level mounting faces above the table")
    args = parser.parse_args()
    if args.candidate_dir is None:
        if args.level_mount_mm is not None:
            parser.error("--level-mount-mm needs a separate --candidate-dir")
        build(args.source)
    else:
        args.candidate_dir.mkdir(parents=True, exist_ok=False)
        build(args.source, args.candidate_dir / PIPER_URDF.name, level_mount_mm=args.level_mount_mm)
        for asset in [*PIPER_URDF.parent.glob("*.STL"), PIPER_URDF.with_name("LICENSE")]:
            shutil.copyfile(asset, args.candidate_dir / asset.name)
