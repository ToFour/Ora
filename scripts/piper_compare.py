"""Prepare or run a single endpoint comparison from a frozen Ora observation."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ora.robot.controllers import EefPoseController
from ora.robot.piper import PiperPair, checked, make_controller, measure, site_config, station
from scripts.piper_infer import canonical, plan


def goals(pair, state, actions, side):
    offset = side * 10
    anchor = EefPoseController._rot6d_to_matrix(state[offset + 3 : offset + 9], "anchor")
    rows = []
    for action in actions:
        tcp = np.eye(4)
        tcp[:3, 3] = state[offset : offset + 3] + action[offset : offset + 3]
        tcp[:3, :3] = EefPoseController._rot6d_to_matrix(action[offset + 3 : offset + 9], "action") @ anchor
        # SDK move_p targets the native base-relative flange, without TCP offsets.
        flange = np.linalg.inv(pair.bases[side]) @ tcp @ np.linalg.inv(pair.tools[side])
        pose = np.r_[flange[:3, 3], Rotation.from_matrix(flange[:3, :3]).as_euler("xyz")]
        rebuilt = pair.bases[side] @ flange @ pair.tools[side]
        np.testing.assert_allclose(rebuilt, tcp, atol=1e-10)
        rows.append(dict(tcp=tcp.tolist(), flange_pose=pose.tolist()))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("episode", type=Path, help="Frozen input.json and policy.jsonl directory")
    parser.add_argument("--site", type=Path, default=Path.home() / "code/Fast-RUA/station")
    parser.add_argument("--side", choices=["left", "right"], default="left")
    parser.add_argument("--row", type=int, choices=range(5), default=0)
    parser.add_argument("--method", choices=["mink", "movep"], default="mink")
    parser.add_argument("--execute", action="store_true", help="Send ONE endpoint to the selected arm")
    args = parser.parse_args()
    cfg = site_config(args.site)
    pair = PiperPair(cfg)
    recorded = json.loads((args.episode / "input.json").read_text())
    policy = json.loads((args.episode / "policy.jsonl").read_text().splitlines()[0])
    q = np.array(recorded["q"])
    state = np.array(recorded["state"])
    actions = np.array(policy["actions"])
    np.testing.assert_allclose(pair.encode(q), state, atol=1e-6)
    controller = make_controller(pair)
    knots, _ = plan(controller, actions, state, canonical(q, pair.width), None)
    side = ("left", "right").index(args.side)
    targets = goals(pair, state, actions, side)
    for row, knot in zip(targets, knots, strict=True):
        tcp = np.array(row["tcp"])
        realized = pair.fk(side, knot.reshape(2, 7)[side, :6])
        row["mink_joints"] = knot.reshape(2, 7)[side, :6].tolist()
        row["mink_position_error_mm"] = float(1000 * np.linalg.norm(realized[:3, 3] - tcp[:3, 3]))
        row["mink_rotation_error_deg"] = float(
            np.rad2deg(Rotation.from_matrix(realized[:3, :3] @ tcp[:3, :3].T).magnitude())
        )
    report = dict(
        mode="endpoint, wait for settling; not a 30 Hz playback comparison",
        source_q=q.tolist(),
        side=args.side,
        targets=targets,
    )
    output = args.episode / "compare-plan.json"
    output.write_text(json.dumps(report, indent=2))
    print("PLAN", output)
    print("Mink position errors mm", [round(r["mink_position_error_mm"], 3) for r in targets])
    if not args.execute:
        print("Preview only. No CAN connection.")
        return
    target = targets[args.row]
    expected = np.array(target["tcp"])
    with station(cfg) as arms:
        before = checked(arms)
        if np.max(abs(before[:, :6] - q[:, :6])) > 0.02 or np.max(abs(before[:, 6] - q[:, 6])) > 0.002:
            raise RuntimeError("Start pose differs from frozen observation; capture a fresh comparison episode")
        # A single endpoint is explicitly selected. Grippers and the other arm receive no commands.
        arm, _ = arms[side]
        output = args.episode / f"compare-{args.method}-{args.side}-{args.row}-{time.time_ns()}.json"
        result = dict(method=args.method, row=args.row, before=before.tolist(), target=target)
        output.write_text(json.dumps(result, indent=2))
        arm.set_speed_percent(cfg["speed_percent"])
        if args.method == "movep":
            arm.move_p(target["flange_pose"])
        else:
            arm.move_j(target["mink_joints"])
        history = []
        started = time.monotonic()
        stable_since = None
        previous = before.copy()
        try:
            while True:
                time.sleep(0.05)
                current = measure(arms)
                if np.max(abs(current[1 - side] - before[1 - side])) > 0.005:
                    raise RuntimeError("Other arm changed")
                if np.max(abs(current[:, 6] - before[:, 6])) > 0.002:
                    raise RuntimeError("Gripper feedback changed")
                for k, (device, gripper) in enumerate(arms):
                    feedback = device.get_arm_status()
                    grip_feedback = gripper.get_gripper_status()
                    if any(x is None or not 0 <= time.time() - x.timestamp < 0.1 for x in (feedback, grip_feedback)):
                        raise RuntimeError("Status feedback stale")
                    msg = feedback.msg
                    allowed = (0, 255) if k == side and args.method == "movep" else (1, 255)
                    if msg.arm_status != 0 or msg.ctrl_mode != 1 or msg.mode_feedback not in allowed:
                        raise RuntimeError(f"Unexpected mode or fault: {msg}")
                    if device.get_joints_enable_status_list() != [True] * 6:
                        raise RuntimeError("Joint enable state changed")
                tcp = pair.fk(side, current[side, :6])
                table = np.linalg.inv(pair.table_to_ora) @ tcp
                finger_points = table[:3, 3] + np.array([[0.05, 0, 0], [-0.05, 0, 0]]) @ table[:3, :3].T
                if finger_points[:, 2].min() < 0.05:
                    raise RuntimeError("Finger-table clearance below 50 mm")
                if np.linalg.norm(tcp[:3, 3] - pair.fk(side, before[side, :6])[:3, 3]) > 0.12:
                    raise RuntimeError("TCP left the endpoint test region")
                other_tcp = pair.fk(1 - side, current[1 - side, :6])
                if np.linalg.norm(tcp[:3, 3] - other_tcp[:3, 3]) < 0.20:
                    raise RuntimeError("Arms approaching each other")
                status = arm.get_arm_status().msg
                if status.arm_status != 0 or status.ctrl_mode != 1:
                    raise RuntimeError(f"Controller fault: {status}")
                elapsed = time.monotonic() - started
                history.append(dict(t=elapsed, q=current.tolist()))
                stable = np.max(abs(current[side, :6] - previous[side, :6])) < 0.0005
                stable_since = (stable_since if stable_since is not None else elapsed) if stable else None
                if elapsed > 1 and stable_since is not None and elapsed - stable_since > 0.5:
                    break
                if elapsed > 10:
                    raise RuntimeError("Endpoint did not settle in 10 seconds")
                previous = current.copy()
            actual = pair.fk(side, current[side, :6])
            result.update(
                actual_tcp=actual.tolist(),
                measured=current.tolist(),
                position_error_mm=float(1000 * np.linalg.norm(actual[:3, 3] - expected[:3, 3])),
                rotation_error_deg=float(
                    np.rad2deg(Rotation.from_matrix(actual[:3, :3] @ expected[:3, :3].T).magnitude())
                ),
            )
            print("RESULT", result)
        except Exception as exc:
            result["error"] = str(exc)
            arm.electronic_emergency_stop()
            result["emergency_stop_sent"] = True
            raise
        finally:
            result["feedback"] = history
            output.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
