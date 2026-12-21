"""Supervised single-chunk replay from park. No automatic enabling, reset, or subsequent inference."""

import time

import numpy as np
from scipy.spatial.transform import Rotation

from ora.robot.piper import measure


def checked(arms):
    for arm, grip in arms:
        status = arm.get_arm_status()
        g = grip.get_gripper_status()
        if any(x is None or not 0 <= time.time() - x.timestamp < 0.1 for x in (status, g)):
            raise RuntimeError("Missing status")
        m = status.msg
        if (
            m.arm_status != 0
            or m.ctrl_mode != 1
            or m.mode_feedback != 1
            or arm.get_joints_enable_status_list() != [True] * 6
            or not g.msg.foc_status.driver_enable_status
            or g.msg.foc_status.driver_error_status
        ):
            raise RuntimeError(f"Unexpected controller status {m}")
    q = measure(arms)
    if not np.isfinite(q).all():
        raise RuntimeError("Nonfinite feedback")
    return q


def trajectory(pair, anchor, actions):
    """Explicitly retime five anchor-relative poses in free space, leaving the grippers near open."""
    if np.max(abs(anchor[:, :6])) > 0.005 or np.min(anchor[:, 6]) < 0.066:
        raise ValueError("Replay requires parked arms and open grippers")
    knots = pair.plan(anchor, actions, retime=True)
    prev = anchor
    segments = []
    for knot in knots:
        if (
            np.min(knot[:, 6]) < 0.066
            or np.max(abs(knot[:, :6])) > 1.65
            or np.max(abs(knot[:, 1:3])) > 0.15
            or np.max(abs(knot[:, 0])) > 0.7
        ):
            raise ValueError("Outside parked free-space replay envelope")
        # Quintic smoothstep peaks at 1.875 times the average speed.
        steps = max(15, int(np.ceil(1.875 * np.max(abs(knot[:, :6] - prev[:, :6])) / (0.22 * 0.04))))
        t = np.arange(1, steps + 1)[:, None, None] / steps
        segment = prev + (knot - prev) * t**3 * (10 - 15 * t + 6 * t**2)
        for row in segment:
            for side in range(2):
                xyz = pair.fk(side, row[side, :6])[:3, 3] - pair.bases[side][:3, 3]
                if not (0.14 < xyz[0] < 0.26 and abs(xyz[1]) < 0.06 and 0.16 < xyz[2] < 0.28):
                    raise ValueError("TCP outside free-space corridor")
        segments.append(segment)
        prev = knot
    return segments


def replay(pair, arms, anchor, actions, *, resume_first=False):
    segments = trajectory(pair, anchor, actions)
    previous = checked(arms)
    if resume_first:
        distance = np.max(abs(segments[0] - previous), axis=(1, 2))
        idx = int(distance.argmin())
        if distance[idx] > 0.01:
            raise RuntimeError("Position off original trajectory")
        segments[0] = segments[0][idx:]
    elif np.max(abs(previous - anchor)) > 0.002:
        raise RuntimeError("Pose changed since capture")
    return follow(arms, previous, segments)


def follow(arms, previous, segments):
    """Send only short position targets, waiting for measured progress."""
    for arm, _ in arms:
        arm.set_speed_percent(5)
    for i, segment in enumerate(segments):
        for target in segment:
            start = time.monotonic()
            while True:
                q = checked(arms)
                gap = np.max(abs(previous[:, :6] - q[:, :6]))
                if gap > 0.055 or np.min(q[:, 6]) < 0.063 or time.monotonic() - start > 0.8:
                    raise RuntimeError(f"Tracking fault: {gap:.4f} rad")
                if gap < 0.017:
                    break
                time.sleep(0.01)
            for (arm, _), row in zip(arms, target, strict=True):
                arm.move_j(row[:6].tolist())
            previous = target
            time.sleep(0.06)
        for (_, grip), row in zip(arms, previous, strict=True):
            grip.move_gripper_m(float(row[6]), force=1.0)
        deadline = time.monotonic() + 1.5
        while True:
            time.sleep(0.1)
            q = checked(arms)
            err = np.max(abs(previous[:, :6] - q[:, :6]))
            if err <= 0.015 and np.max(abs(previous[:, 6] - q[:, 6])) <= 0.003:
                break
            if time.monotonic() > deadline:
                raise RuntimeError(f"Knot {i} failed to settle: {err}")
        print("Reached", i + 1, "max error rad", round(float(err), 5), "measured", q.tolist(), flush=True)
    return q


def free_space(pair, anchor, knots, *, scene=None):
    """Low-speed supervised motion in two disjoint volumes above the table."""
    prev = anchor
    segments = []
    for knot in knots:
        if not np.isfinite(knot).all() or np.any(knot[:, :6] < pair.lo) or np.any(knot[:, :6] > pair.hi):
            raise ValueError("Invalid joint target")
        if (
            np.min(knot[:, 6]) < 0.064
            or np.max(knot[:, 6]) > 0.070
            or np.any(abs(knot[:, :6]) > np.deg2rad([40, 105, 110, 85, 68, 95]))
        ):
            raise ValueError("Outside supervised open-gripper envelope")
        steps = max(4, int(np.ceil(1.875 * np.max(abs(knot[:, :6] - prev[:, :6])) / 0.012)))
        t = np.arange(1, steps + 1)[:, None, None] / steps
        segment = prev + (knot - prev) * t**3 * (10 - 15 * t + 6 * t**2)
        for row in segment:
            for side in range(2):
                frame = pair.bases[side]
                sign = 1 if side == 0 else -1
                for (mount, axis), angle in zip(pair.chains[side], row[side, :6], strict=True):
                    frame = frame @ mount
                    frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
                    if frame[2, 3] < 0.87 or frame[1, 3] * sign < 0.115:
                        raise ValueError("Link outside supervised volume")
                tcp = frame @ pair.tools[side]
                if not (0.39 < tcp[0, 3] < 0.80 and 0.115 < sign * tcp[1, 3] < 0.49 and tcp[2, 3] < 1.19):
                    raise ValueError("TCP outside supervised volume")
                if tcp[2, 3] <= 0.925:
                    if scene is None:
                        raise ValueError("Approach requires a calibrated depth scene")
                    scene.check(tcp)
        segments.append(segment)
        prev = knot
    return segments


def execute_chunk(pair, arms, anchor, actions, *, scene=None):
    knots = pair.plan(anchor, actions, retime=True)
    if np.max(abs(np.diff(np.concatenate(([anchor], knots))[:, :, :6], axis=0))) > 0.18:
        raise ValueError("Large joint jump in continuous operation")
    segments = free_space(pair, anchor, knots, scene=scene)
    if scene is not None and time.monotonic() - scene.stamp > 0.25:
        raise RuntimeError("Stale scene during planning")
    if np.max(abs(checked(arms) - anchor)) > 0.004:
        raise RuntimeError("Pose changed during inference")
    return follow(arms, anchor, segments)
