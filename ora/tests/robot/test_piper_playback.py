import asyncio
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from scripts import piper_infer as infer


def test_launch_modes():
    argv = ["--execute", "--prompt", "test"]
    direct = infer.parse_args(argv)
    assert not direct.table_check and direct.away_target_pixel is None
    pixels = ["--away-target-pixel", "100", "200"]
    guarded = infer.parse_args(argv + pixels, supervised=True)
    assert guarded.table_check and guarded.away_target_pixel == [100, 200]
    with pytest.raises(SystemExit):
        infer.parse_args(argv, supervised=True)
    with pytest.raises(SystemExit):
        infer.parse_args(argv + pixels)
    with pytest.raises(SystemExit):
        infer.parse_args(argv + ["--table-check"])


def playback(monkeypatch, writes, table=None):
    monkeypatch.setattr(infer, "checked", lambda arms: np.zeros((2, 7)))
    arm = SimpleNamespace(move_j=lambda row: writes.append((threading.current_thread(), row[0])))
    grip = SimpleNamespace(move_gripper_m=lambda width: None)
    return infer.PiperPlayback(
        SimpleNamespace(width=0.07), [(arm, grip)] * 2, np.tile([-1.0, 1.0], (14, 1)), np.zeros(14), table
    )


def test_thread_playback(monkeypatch):
    writes = []

    async def run():
        worker = playback(monkeypatch, writes)
        try:
            rows = np.zeros((5, 14))
            rows[:, 0] = np.arange(5) * 0.01
            await infer.while_playing(worker.submit(rows, [False] * 2), worker)
            n = len(writes)
            time.sleep(0.06)  # deliberately block asyncio, as synchronous logging might
            assert len(writes) > n + 4
            await infer.while_playing(worker.submit(rows, [False] * 2), worker)
            await infer.while_playing(worker.finished, worker)
        finally:
            worker.close()
        assert not worker.thread.is_alive()
        assert all(t is worker.thread for t, _ in writes)
        assert any(0 < x < 0.01 for _, x in writes)
        assert worker.engine.underflows >= 1

    asyncio.run(asyncio.wait_for(run(), 3))


def test_fault_stops_writer(monkeypatch):
    writes = []

    async def run():
        worker = playback(monkeypatch, writes)
        try:
            rows = np.zeros((5, 14))
            rows[1, 1] = np.nan
            await infer.while_playing(worker.submit(rows, [False] * 2), worker)
        finally:
            worker.close()

    with pytest.raises((ValueError, RuntimeError), match="finite"):
        asyncio.run(asyncio.wait_for(run(), 3))
    assert not writes


def test_close_mid_chunk(monkeypatch):
    writes = []

    async def run():
        worker = playback(monkeypatch, writes)
        try:
            await infer.while_playing(worker.submit(np.zeros((5, 14)), [False] * 2), worker)
        finally:
            worker.close()
        assert not worker.thread.is_alive()
        n = len(writes)
        await asyncio.sleep(0.02)
        assert n > 0 and len(writes) == n

    asyncio.run(asyncio.wait_for(run(), 3))


def test_checked_contact_stops_both(monkeypatch):
    stops = []
    arm = SimpleNamespace(electronic_emergency_stop=lambda: stops.append(True))

    def contact(q):
        raise RuntimeError("table contact")

    async def run():
        monkeypatch.setattr(infer, "checked", lambda arms: np.zeros((2, 7)))
        worker = infer.PiperPlayback(
            SimpleNamespace(width=0.07),
            [(arm, None)] * 2,
            np.tile([-1.0, 1.0], (14, 1)),
            np.zeros(14),
            SimpleNamespace(check=contact),
        )
        try:
            await infer.while_playing(asyncio.sleep(5), worker)
        finally:
            worker.close()

    with pytest.raises(RuntimeError, match="table contact"):
        asyncio.run(asyncio.wait_for(run(), 3))
    assert len(stops) == 2


def synthetic_floor():
    from ora.robot.piper_table import PiperFloor

    def fk(side, joints):
        tcp = np.eye(4)
        tcp[2, 3] = 0.010 + joints[0]
        return tcp

    floor = PiperFloor.__new__(PiperFloor)
    floor.pair = SimpleNamespace(fk=fk, width=0.07)
    floor.height = 0.0
    floor.parts = [[], []]
    floor._at = lambda side, q: floor._planes(side, np.array([0, 0, 1]), fk(side, q)[2, 3])
    floor._lift = lambda side, goal, widths, starts: goal  # isolate the fallback path clipper
    return floor


def test_project_raw_actions_without_mutation():
    floor = synthetic_floor()
    state = np.array([0, 0, 0.010, 1, 0, 0, 0, 1, 0, 1] * 2)
    actions = np.tile([0.02, -0.01, -0.009, 1, 0, 0, 0, 1, 0, 0] * 2, (5, 1))
    original = actions.copy()
    result = floor.project(actions, state)
    np.testing.assert_array_equal(actions, original)
    original[:, [2, 12]] = -0.005
    np.testing.assert_allclose(result, original)
    np.testing.assert_allclose(result[:, 2] + state[2], 0.005)


def test_limit_arm_and_grip_independently():
    floor = synthetic_floor()
    start = np.zeros(7)
    down = start.copy()
    down[0], down[6] = -0.009, 0.070
    arm, grip = floor.limit(0, start, start, down)
    assert 0.005 <= arm[0] + 0.010 < 0.005018
    assert grip == 0.070
    # A tilted finger drops 0.2 mm for each extra mm of opening.
    floor.parts[0] = [(np.zeros((1, 3)), np.array([0, 0, -0.2]))]
    up = down.copy()
    up[0] = 0.015
    arm, grip = floor.limit(0, start, start, up)
    np.testing.assert_allclose(arm, floor.joint_command(up[:6]))
    assert grip == pytest.approx(0.025)
    # Wait for actual lift even though the previous arm target was high.
    last = np.r_[arm, grip]
    assert floor.limit(0, start, last, up)[1] == pytest.approx(0.025)
    assert floor.limit(0, last, last, up)[1] == pytest.approx(0.070)
    # Below the floor, never hold back a safe retreat just because width is unsafe.
    start[0] = -0.006
    arm, grip = floor.limit(0, start, None, up)
    assert grip is None
    np.testing.assert_allclose(arm, floor.joint_command(up[:6]))
    arm, grip = floor.limit(0, start, None, down)
    assert arm is None and grip is None


def test_floor_clips_only_one_arm_and_resumes(monkeypatch):
    sent = [[], []]
    grips = [[], []]
    monkeypatch.setattr(infer, "checked", lambda arms: np.zeros((2, 7)))
    arms = [(SimpleNamespace(move_j=sent[i].append), SimpleNamespace(move_gripper_m=grips[i].append)) for i in range(2)]
    floor = synthetic_floor()

    async def run():
        worker = infer.PiperPlayback(
            SimpleNamespace(width=0.07), arms, np.tile([-1.0, 1.0], (14, 1)), np.zeros(14), floor=floor
        )
        try:
            rows = np.zeros((5, 14))
            rows[:, 0] = -0.02
            await infer.while_playing(worker.submit(rows, [False] * 2), worker)
            await infer.while_playing(worker.finished, worker)
            assert worker.blocked[0] and not worker.blocked[1]
            assert sent[0][-1][0] == pytest.approx(-0.005, abs=1.8e-5)
            assert grips[0][-1] == pytest.approx(0.07)
            rows[:, 0] = 0.01
            await infer.while_playing(worker.submit(rows, [False] * 2), worker)
            await infer.while_playing(worker.finished, worker)
            assert sent[0][-1][0] == pytest.approx(0.01, abs=1e-5)
            assert all(row[0] >= -0.005 for row in sent[0])
            assert list(map(len, grips)) == list(map(len, sent))
        finally:
            worker.close()

    asyncio.run(asyncio.wait_for(run(), 3))


def test_floor_real_mesh():
    pytest.importorskip("mujoco")
    from ora.robot.piper import PIPER_URDF, PiperPair
    from ora.robot.piper_table import PiperFloor, PiperTable

    cfg = {"urdf": PIPER_URDF}
    pair = PiperPair(cfg)
    floor = PiperFloor(pair, cfg)
    reference = PiperTable(pair, cfg)
    reference.both = False  # isolate the mesh-height computation from inter-arm contacts
    rng = np.random.default_rng(42)
    for _ in range(100):
        q = np.column_stack((rng.uniform(pair.lo, pair.hi), rng.uniform(0, pair.width, 2)))
        reference.clearance(q)
        for side, arm in enumerate(("left", "right")):
            lowest = min(
                float((v @ reference.data.geom_xmat[g].reshape(3, 3).T + reference.data.geom_xpos[g])[:, 2].min())
                for g, v in reference.meshes
                if reference.model.body(reference.model.geom_bodyid[g]).name.startswith(arm + "_")
            )
            tcp = pair.fk(side, q[side, :6])[2, 3]
            expected = min(lowest, tcp) - 0.78
            assert floor.clearance(side, q[side]) == pytest.approx(expected, abs=1e-8)
            joints, _ = floor.limit(side, q[side], None, q[side])
            assert (joints is not None) == (expected >= 0.005)


@pytest.mark.parametrize(
    "start, goal",
    [
        # Reconstructed from the two right-arm stalls (metres and radians).
        (
            [0.53710765, 2.69627161, -2.54090203, 0.05822417, 1.09782919, -0.16737704, 0.0643],
            [0.65516761, 2.7507838, -2.65879901, 0.04785172, 1.17351181, -0.31366504, 0.06331121],
        ),
        (
            [0.62285562, 2.7678485, -2.70941561, 0.08283331, 1.22106798, 0, 0.0529],
            [0.68197514, 2.84376428, -2.8038729, 0.04930221, 1.09507906, 0.00160848, 0.06171548],
        ),
    ],
)
def test_floor_slide_and_close(start, goal):
    pytest.importorskip("mujoco")
    from ora.robot.piper import PIPER_URDF, PiperPair
    from ora.robot.piper_table import PiperFloor

    cfg = {"urdf": PIPER_URDF}
    pair = PiperPair(cfg)
    floor = PiperFloor(pair, cfg)
    start, goal = np.array(start), np.array(goal)
    goal[6] = 0.01
    joints, width = floor.limit(1, start, start, goal)
    assert width == pytest.approx(0.01)
    desired = pair.fk(1, goal[:6])
    sent = pair.fk(1, joints)
    np.testing.assert_allclose(sent[:2, 3], desired[:2, 3], atol=0.0002)
    assert sent[2, 3] > desired[2, 3]
    assert floor.clearance(1, np.r_[joints, width]) >= floor.margin
    for opening in (start[6], width):
        heights = [floor.clearance(1, np.r_[q, opening]) for q in np.linspace(start[:6], joints, 101)]
        assert min(heights) >= min(heights[0], floor.margin) - 1e-10
