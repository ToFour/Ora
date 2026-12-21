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
    np.testing.assert_allclose(state[0, 3:9], [0, -1, 0, 1, 0, 0], atol=1e-6)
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
