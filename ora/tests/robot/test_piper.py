import json
from types import SimpleNamespace
from xml.etree import ElementTree as ET

import numpy as np
import pytest

from ora.robot.piper import PIPER_URDF, PiperPair, make_controller, measure, origin, site_config
from scripts.build_piper_ora import build


@pytest.fixture
def native(tmp_path):
    xml = ["<robot>"]
    for side, x in zip(("left", "right"), (0, 0.63)):
        for name, xyz in [
            ("mount", f"{x} 0 0"),
            ("joint6_to_gripper_base", "0 0 0"),
            ("calibrated_tcp_mount", "0 0 .14"),
        ]:
            parent = "world" if name == "mount" else f"{side}_gripper_base"
            xml.append(
                f'<joint name="{side}_{name}" type="fixed"><parent link="{parent}"/>'
                f'<child link="{side}_{name}"/><origin xyz="{xyz}" rpy="0 0 0"/></joint>'
            )
        for i in range(1, 7):
            xml.append(
                f'<joint name="{side}_joint{i}" type="revolute"><parent link="arm"/><origin xyz=".02 0 0" rpy="0 0 0"/>'
                '<axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>'
            )
    path = tmp_path / "pair.urdf"
    path.write_text("".join(xml) + "</robot>")
    return path


@pytest.fixture
def pair(tmp_path, native):
    path = tmp_path / "piper-ora.urdf"
    build(native, path)
    return PiperPair({"urdf": path})


def test_no_double_alignment(native, tmp_path):
    with pytest.raises(ValueError, match="Expected piper-ora"):
        PiperPair({"urdf": native})
    with pytest.raises(ValueError, match="unconverted"):
        build(PIPER_URDF, tmp_path / "double.urdf")


def test_height_uses_table_not_base_midpoint(native, tmp_path):
    root = ET.parse(native)
    for arm, z in (("left", 0.013), ("right", 0.008)):
        root.find(f"joint[@name='{arm}_mount']/origin").set("xyz", f"0 0 {z}")
    root.write(native)
    path = tmp_path / "piper-ora.urdf"
    build(native, path)
    pair = PiperPair({"urdf": path})
    assert pair.table_to_ora[2, 3] == 0.780
    np.testing.assert_allclose([b[2, 3] for b in pair.bases], [0.793, 0.788], atol=1e-12)


def test_axial_alignment_only(native, tmp_path):
    tree = ET.parse(native)
    xy = [[0.008, 0.001], [0.011, -0.002]]
    for side, (x, y) in zip(("left", "right"), xy, strict=True):
        tree.find(f"joint[@name='{side}_calibrated_tcp_mount']/origin").set("xyz", f"{x} {y} 0.145")
    tree.write(native)
    path = tmp_path / "axial.urdf"
    build(native, path)
    pair = PiperPair({"urdf": path})
    np.testing.assert_allclose(np.asarray(pair.tools)[:, :2, 3], xy, atol=1e-12)
    for tool in pair.tools:
        assert 0.1358 - tool[2, 3] == pytest.approx(0.0121)


def test_station_extrinsics():
    pair = PiperPair({"urdf": PIPER_URDF})
    np.testing.assert_allclose(np.mean(pair.bases, axis=0)[:2, 3], [0.2525, 0], atol=1e-12)
    assert pair.table_to_ora[2, 3] == 0.780
    np.testing.assert_allclose(pair.table_to_ora[:3, 2], [0, 0, 1], atol=1e-12)
    for tool in pair.tools:
        assert tool[2, 3] == pytest.approx(0.1237)
        np.testing.assert_allclose(tool[:3, :3], [[0, 1, 0], [-1, 0, 0], [0, 0, 1]], atol=1e-12)
    frames = json.loads(PIPER_URDF.with_suffix(".extrinsics.json").read_text())["T_parent_from_child"]
    for joint in ET.parse(PIPER_URDF).findall("joint[@type='fixed']"):
        entry = frames[joint.find("child").get("link")]
        assert entry["parent"] == joint.find("parent").get("link")
        np.testing.assert_allclose(entry["matrix"], origin(joint), atol=1e-12)


def test_fk_and_ik_sites_match_urdf():
    mj = pytest.importorskip("mujoco")
    pytest.importorskip("mink")
    pair = PiperPair({"urdf": PIPER_URDF})
    model = mj.MjModel.from_xml_path(str(PIPER_URDF))
    data = mj.MjData(model)
    controller = make_controller(pair)
    rng = np.random.default_rng(27)
    for side, arm in enumerate(("left", "right")):
        ik = mj.MjData(controller.models[side])
        for q in rng.uniform(pair.lo[side], pair.hi[side], size=(10, 6)):
            for i, value in enumerate(q):
                data.joint(f"{arm}_joint{i + 1}").qpos[0] = value
                ik.joint(f"arm{side}_joint{i}").qpos[0] = value
            mj.mj_forward(model, data)
            mj.mj_forward(controller.models[side], ik)
            expected = pair.fk(side, q)
            for frame in (data.body(f"{arm}_calibrated_tcp"), ik.site(f"tcp{side}")):
                np.testing.assert_allclose(frame.xpos, expected[:3, 3], atol=1e-10)
                np.testing.assert_allclose(frame.xmat.reshape(3, 3), expected[:3, :3], atol=1e-10)


def test_state_axes_and_grip(pair):
    q = np.zeros((2, 7))
    q[0, 6] = 0.07
    state = pair.encode(q).reshape(2, 10)
    np.testing.assert_allclose(state[:, :3], [[0.2525, 0.195, 0.9037], [0.2525, -0.435, 0.9037]], atol=1e-6)
    np.testing.assert_allclose(state[0, 3:9], [-1, 0, 0, 0, -1, 0], atol=1e-6)
    assert state[:, 9].tolist() == [0, 1]


def test_site_selects_baked_urdf(tmp_path, native, monkeypatch):
    from ora.robot import piper

    active = tmp_path / "active"
    active.mkdir()
    source = active / "dual_piper_calibrated.urdf"
    source.write_bytes(native.read_bytes())
    model = tmp_path / "piper-ora.urdf"
    build(source, model)
    monkeypatch.setattr(piper, "PIPER_URDF", model)
    setup = dict(
        station_id="test",
        can_speed_percent=10,
        can_interfaces=dict(left="can0", right="can1"),
        camera_serials=dict(head="top", left_wrist="left", right_wrist="right"),
    )
    (tmp_path / "station.local.json").write_text(json.dumps(setup))
    info = dict(all_quality_gates_passed=True, generated_at="test")
    arms = {s: dict(metadata=dict(camera_serial=s)) for s in ("left", "right")}
    (active / "calibration.json").write_text(
        json.dumps(dict(station_id="test", lifecycle=dict(state="active", **info), arms=arms))
    )
    (active / "head_to_table.json").write_text(
        json.dumps(dict(station_id="test", status="active", camera_serial="top", **info))
    )
    assert site_config(tmp_path)["urdf"] == model
    model.write_bytes(model.read_bytes() + b" ")
    with pytest.raises(ValueError, match="extrinsics"):
        site_config(tmp_path)
    source.write_bytes(native.read_bytes() + b" ")
    with pytest.raises(ValueError, match="Calibration changed"):
        site_config(tmp_path)


def test_stale_feedback():
    arm = SimpleNamespace(get_joint_angles=lambda: SimpleNamespace(timestamp=0))
    grip = SimpleNamespace(get_gripper_status=lambda: None)
    with pytest.raises(RuntimeError, match="stale"):
        measure([(arm, grip)])


def test_camera_binding(tmp_path):
    active = tmp_path / "active"
    active.mkdir()
    info = dict(station_id="pair", state="active", status="active", all_quality_gates_passed=True, generated_at="test")
    arms = {side: dict(metadata=dict(camera_serial=side)) for side in ("left", "right")}
    (active / "calibration.json").write_text(json.dumps(dict(**info, arms=arms, lifecycle=info)))
    (active / "head_to_table.json").write_text(json.dumps(dict(**info, camera_serial="top")))
    (tmp_path / "station.local.json").write_text(
        json.dumps(dict(**info, camera_serials=dict(head="top", left_wrist="right", right_wrist="left")))
    )
    with pytest.raises(ValueError, match="binding"):
        site_config(tmp_path)


def test_speed_feedback_is_transient_during_joint_mode_setup():
    import time

    from ora.robot.piper import checked, prepare_joint_mode

    class Arm:
        mode = 1

        def set_speed_percent(self, _):
            self.mode = 0xFF

        def set_motion_mode(self, mode):
            assert mode == "j"
            self.mode = 1

        def get_arm_status(self):
            return SimpleNamespace(
                timestamp=time.time(), msg=SimpleNamespace(arm_status=0, ctrl_mode=1, mode_feedback=self.mode)
            )

        def get_joints_enable_status_list(self):
            return [True] * 6

        def get_joint_angles(self):
            return SimpleNamespace(timestamp=time.time(), msg=[0.0] * 6)

    def grip_status():
        foc = SimpleNamespace(driver_enable_status=True, driver_error_status=False)
        return SimpleNamespace(timestamp=time.time(), msg=SimpleNamespace(mode="width", value=0.07, foc_status=foc))

    arms = [(Arm(), SimpleNamespace(get_gripper_status=grip_status)) for _ in range(2)]
    arms[0][0].set_speed_percent(10)
    with pytest.raises(RuntimeError, match="left PiPER"):
        checked(arms)
    prepare_joint_mode(arms, 10)
    assert checked(arms).shape == (2, 7)


def test_ora_text_log(tmp_path, capsys):
    from ora.robot.client import Turn
    from scripts.piper_infer import log_turn

    path = tmp_path / "session.jsonl"
    actions = np.zeros((5, 20))
    for i, turn in enumerate([Turn(actions, ["测试\n一", "二"]), Turn(None)]):
        log_turn(path, i, "test", np.zeros(20), turn)
    first, last = map(json.loads, path.read_text().splitlines())
    assert first["reasoning"] == ["测试\n一", "二"] and first["actions"] == actions.tolist()
    assert last["reasoning"] == [] and last["actions"] is None
    output = capsys.readouterr().out
    assert output == "[Ora 0] 测试\n一\n[Ora 0] 二\n"


def test_comparison_flange_conversion(pair):
    from scipy.spatial.transform import Rotation

    from scripts.piper_compare import goals

    q = np.zeros((2, 7))
    q[:, 6] = pair.width
    state = pair.encode(q)
    identity = [1, 0, 0, 0, 1, 0]
    action = np.array([0.01, -0.02, 0.03, *identity, 0] * 2)
    for side in (0, 1):
        target = goals(pair, state, [action], side)[0]
        xyzrpy = np.array(target["flange_pose"])
        flange = np.eye(4)
        flange[:3, :3] = Rotation.from_euler("xyz", xyzrpy[3:]).as_matrix()
        flange[:3, 3] = xyzrpy[:3]
        reconstructed = pair.bases[side] @ flange @ pair.tools[side]
        np.testing.assert_allclose(
            reconstructed[:3, 3], pair.fk(side, q[side, :6])[:3, 3] + [0.01, -0.02, 0.03], atol=1e-7
        )
        np.testing.assert_allclose(reconstructed[:3, :3], pair.fk(side, q[side, :6])[:3, :3], atol=1e-7)


def test_encode_uses_actual_feedback_outside_nominal_limits(pair, caplog):
    q = np.zeros((2, 7))
    q[:, 6] = pair.width
    q[0, 1] = pair.hi[0, 1] + 0.01
    state = pair.encode(q).reshape(2, 10)
    actual = pair.fk(0, q[0, :6])
    np.testing.assert_allclose(state[0, :3], actual[:3, 3], atol=1e-7)
    np.testing.assert_allclose(state[0, 3:9], actual[:3, :2].T.flatten(), atol=1e-7)
    clipped = q.copy()
    clipped[0, :6] = np.clip(q[0, :6], pair.lo[0], pair.hi[0])
    assert not np.allclose(state[0, 3:9], pair.encode(clipped).reshape(2, 10)[0, 3:9])
    assert "outside nominal limits" in caplog.text


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_encode_rejects_nonfinite_feedback(pair, value):
    q = np.zeros((2, 7))
    q[0, 0] = value
    with pytest.raises(ValueError, match="Nonfinite"):
        pair.encode(q)
