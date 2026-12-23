import hashlib
import json
import struct
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ora.robot.piper import PIPER_URDF, PiperPair, origin
from ora.robot.piper_table import PiperFloor
from scripts.build_piper_ora import build
from scripts.piper_contact_audit import audit, decode_static, heights


def raw_frames(side, q_deg, width_mm):
    def frames(a, b):
        return [[i / 200, struct.pack(">ii", round(a * 1000), round(b * 1000)).hex()] for i in range(20)]

    raw = {f"can{side}{hex(0x2A5 + i)}": frames(*q_deg[i * 2 : i * 2 + 2]) for i in range(3)}
    raw[f"can{side}0x2a8"] = frames(width_mm, -1)
    raw[f"can{side}0x2a3"] = frames(129.57, -170)
    return raw


def test_passive_feedback_units_and_stillness():
    q = [5.834, 105.369, -54.259, -1.649, 35.617, 2.148]
    raw = raw_frames(0, q, 68.6)
    row, quality = decode_static(raw, 0)
    np.testing.assert_allclose(row, [*np.deg2rad(q), 0.0686])
    assert quality["reported_flange_z_mm"] == pytest.approx(129.57)
    raw["can00x2a5"][5][1] = "0000000000000000"
    with pytest.raises(ValueError, match="Moving"):
        decode_static(raw, 0)
    raw["can00x2a6"] = [[t + 1, p] for t, p in raw["can00x2a6"]]
    with pytest.raises(ValueError, match="overlapping"):
        decode_static(raw, 0)


def test_audit_uses_mesh_and_holds_out_each_pose(tmp_path):
    pytest.importorskip("mujoco")
    cfg = {"urdf": PIPER_URDF}
    pair = PiperPair(cfg)
    floor = PiperFloor(pair, cfg)
    cases = []
    for i, q in enumerate(([5, 85, -49, 0, 53, 2], [-4, 101, -65, 1, 55, 5], [30, 119, -100, 0, 65, 2])):
        row = np.r_[np.deg2rad(q), 0.03]
        tcp, mesh = heights(floor, 1, row)
        assert mesh < tcp
        path = tmp_path / f"{i}.json"
        path.write_text(json.dumps(raw_frames(1, q, 30)))
        cases.append(dict(name=str(i), file=path.name, height_mm=[None, mesh - 2.5]))
    manifest = tmp_path / "cases.json"
    manifest.write_text(json.dumps(cases))
    result = audit(manifest)
    assert set(result["arms"]) == {"right"}
    right = result["arms"]["right"]
    np.testing.assert_allclose([r["error_mm"] for r in right["records"]], 2.5, atol=1e-8)
    fit = right["diagnostic_fits"]["world_z_mm"]
    assert fit["offset"] == pytest.approx(-2.5)
    np.testing.assert_allclose(fit["leave_one_out_mm"], 0, atol=1e-8)


def test_level_mounts_preserve_heading_and_table(tmp_path):
    root = ET.Element("robot")
    for side, x in (("left", 0), ("right", 0.6)):
        for suffix in ("mount", "calibrated_tcp_mount"):
            joint = ET.SubElement(root, "joint", name=f"{side}_{suffix}", type="fixed")
            ET.SubElement(joint, "parent", link="world" if suffix == "mount" else "arm")
            ET.SubElement(joint, "child", link=side + suffix)
            ET.SubElement(joint, "origin", xyz=f"{x} 0.03 0.013", rpy="0.01 -0.02 1.53")
    src = tmp_path / "native.urdf"
    ET.ElementTree(root).write(src)
    original = src.read_bytes()
    before, after = tmp_path / "old.urdf", tmp_path / "new.urdf"
    build(src, before)
    build(src, after, level_mount_mm=10)
    assert src.read_bytes() == original
    metadata = json.loads(after.with_suffix(".extrinsics.json").read_text())
    assert metadata["offline_candidate"]["level_mount_mm_above_table"] == 10
    assert metadata["source_sha256"] == hashlib.sha256(original).hexdigest()
    assert metadata["urdf_sha256"] == hashlib.sha256(after.read_bytes()).hexdigest()
    for old, new in zip(ET.parse(before).findall("joint"), ET.parse(after).findall("joint"), strict=True):
        a, b = origin(old), origin(new)
        if old.get("name") in ("left_mount", "right_mount"):
            np.testing.assert_allclose(a[:2, 3], b[:2, 3])
            np.testing.assert_allclose(b[:3, 2], [0, 0, 1], atol=1e-12)
            assert np.arctan2(b[1, 0], b[0, 0]) == pytest.approx(np.arctan2(a[1, 0], a[0, 0]))
            assert b[2, 3] == pytest.approx(0.790)
        else:
            np.testing.assert_allclose(a, b)
    with pytest.raises(ValueError, match="separate candidate"):
        build(src, level_mount_mm=10)
    with pytest.raises(ValueError, match="nonnegative"):
        build(src, after, level_mount_mm=float("nan"))
