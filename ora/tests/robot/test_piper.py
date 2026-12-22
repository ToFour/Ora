import json
from types import SimpleNamespace

import numpy as np
import pytest

from ora.robot.piper import PiperPair, measure, site_config


@pytest.fixture
def pair(tmp_path):
    xml = ["<robot>"]
    for side, x in zip(("left", "right"), (0, 0.63)):
        for name, xyz in [
            ("mount", f"{x} 0 0"),
            ("joint6_to_gripper_base", "0 0 0"),
            ("calibrated_tcp_mount", "0 0 .14"),
        ]:
            xml.append(f'<joint name="{side}_{name}"><origin xyz="{xyz}" rpy="0 0 0"/></joint>')
        for i in range(1, 7):
            xml.append(
                f'<joint name="{side}_joint{i}" type="revolute"><origin xyz=".02 0 0" rpy="0 0 0"/>'
                '<axis xyz="0 0 1"/><limit lower="-2" upper="2"/></joint>'
            )
    path = tmp_path / "pair.urdf"
    path.write_text("".join(xml) + "</robot>")
    return PiperPair({"urdf": path})


def test_state_axes_and_grip(pair):
    q = np.zeros((2, 7))
    q[0, 6] = 0.07
    state = pair.encode(q).reshape(2, 10)
    np.testing.assert_allclose(state[:, :3], [[0.2525, 0.195, 0.92], [0.2525, -0.435, 0.92]], atol=1e-6)
    np.testing.assert_allclose(state[0, 3:9], [-1, 0, 0, 0, -1, 0], atol=1e-6)
    assert state[:, 9].tolist() == [0, 1]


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
    assert capsys.readouterr().out == "[Ora 0] 测试\n一\n[Ora 0] 二\n"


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
