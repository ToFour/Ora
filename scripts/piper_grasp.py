"""Supervised Ora grasp rollout with table and optional inter-arm contact checks."""

import argparse
import asyncio
import json
import struct
import time
from pathlib import Path
from urllib.request import urlopen

import cv2
import numpy as np

from ora.playground.presets import PRESETS
from ora.robot.client import StreamingPolicyClient
from ora.robot.piper import PiperPair, capture, checked, make_controller, measure, site_config, station
from ora.robot.piper_table import PiperTable as Table
from ora.robot.yamctl import LinearChunkPlayback
from scripts.piper_infer import canonical, log_turn, plan

PROMPT = "用左臂夹起蓝色方块。"
TASK = "cube"
TARGET_PIXEL = np.array([630.0, 315.0])
BOTH = False


def target(cfg, pair):
    global TARGET_PIXEL
    raw = urlopen(f"http://127.0.0.1:8766/frame?serial={cfg['serials'][0]}", timeout=2).read()
    (n,) = struct.unpack_from("!I", raw)
    meta = json.loads(raw[4 : 4 + n])
    w, h = meta["width"], meta["height"]
    if (w, h) != (1280, 720):
        raise RuntimeError("Expected native 1280x720 RGB")
    rgb = np.frombuffer(raw, np.uint8, w * h * 3, 4 + n).reshape(h, w, 3)
    depth = np.frombuffer(raw, "<u2", w * h, 4 + n + w * h * 3).reshape(h, w) * meta["depth_units_m"]
    head = json.loads((Path.home() / "code/Fast-RUA/station/active/head_to_table.json").read_text())
    depth *= head["migration_delta"]["depth_scale_correction"]
    K = np.array(meta["K"])
    T = pair.table_to_ora @ np.array(head["T_world_from_camera"])
    lower, upper = ((100, 50, 35), (135, 255, 255)) if TASK == "bottle" else ((85, 90, 55), (125, 255, 255))
    count, labels, stats, centers = cv2.connectedComponentsWithStats(
        cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), lower, upper)
    )
    ids = [
        i
        for i in range(1, count)
        if 200 < stats[i, -1] < 18000
        and (TASK == "bottle" or (160 < centers[i, 0] < 1100 and 90 < centers[i, 1] < 650))
    ]
    if TASK == "bottle":
        ids = sorted(ids, key=lambda i: np.linalg.norm(centers[i] - TARGET_PIXEL))
        ids = ids[:1] if ids and np.linalg.norm(centers[ids[0]] - TARGET_PIXEL) < 100 else []
        if ids:
            TARGET_PIXEL = centers[ids[0]].copy()
    if len(ids) != 1:
        return None
    yy, xx = np.where((labels == ids[0]) & (depth > 0.1) & (depth < 1.5))
    if len(xx) < 100:
        return None
    z = depth[yy, xx]
    xyz = np.stack(((xx - K[0, 2]) / K[0, 0] * z, (yy - K[1, 2]) / K[1, 1] * z, z), axis=-1)
    xyz = xyz @ T[:3, :3].T + T[:3, 3]
    return np.r_[np.median(xyz[:, :2], axis=0), np.percentile(xyz[:, 2], 90)]


async def settle(arms, table, guard):
    previous = guard()
    stable = 0
    while stable < 10:
        await asyncio.sleep(0.05)
        q = guard()
        table.check(q)
        stable = (
            stable + 1
            if np.max(abs(q[:, :6] - previous[:, :6]) if BOTH else abs(q[0, :6] - previous[0, :6])) < 0.0005
            else 0
        )
        previous = q
    return q


async def main():
    cfg = site_config(Path.home() / "code/Fast-RUA/station")
    pair = PiperPair(cfg)
    table = Table(pair, cfg, both=BOTH)
    folder = Path("logs") / f"{TASK}-{'both' if BOTH else 'left'}-joint-home-720p-{time.time_ns()}"
    folder.mkdir(parents=True)
    print("LOG", folder, flush=True)
    with station(cfg) as arms:
        initial = measure(arms)
        (folder / "initial.json").write_text(json.dumps(initial.tolist()))

        def guard():
            q = checked(arms)
            # Verifies the user's requirement to leave the right arm and gripper alone.
            if not BOTH and np.max(abs(q[1] - initial[1])) > 0.005:
                raise RuntimeError("Right side changed")
            return q

        arm = arms[0][0]
        status = arm.get_arm_status().msg
        if status.arm_status == 1:
            arm.reset()
            await asyncio.sleep(2)
            arm.set_motion_mode("j")
            arm.move_j(initial[0, :6].tolist())
            for j in range(1, 7):
                arm.enable(j)
            await asyncio.sleep(1)
        q = guard()
        sides = (0, 1) if BOTH else (0,)
        home_record = json.loads(Path("logs/piper-joints.json").read_text())
        home = np.array([np.deg2rad(home_record[name]["joints_deg"]) for name in ("left", "right")])
        start = q.copy()
        for u in np.linspace(0, 1, 301):
            test = start.copy()
            for side in sides:
                test[side, :6] = (1 - u) * start[side, :6] + u * home[side]
            table.check(test)
        for side in sides:
            arms[side][0].set_speed_percent(cfg["speed_percent"])
            arms[side][0].set_motion_mode("j")
        await asyncio.sleep(0.1)
        duration = 0 if np.max(abs(start[list(sides), :6] - home[list(sides)])) < 0.002 else 10
        began = time.monotonic()
        while True:
            elapsed = time.monotonic() - began
            u = min(elapsed / duration, 1) if duration else 1.0
            u = u * u * (3 - 2 * u)
            q = guard()
            table.check(q)
            for side in sides:
                arms[side][0].move_j(((1 - u) * start[side, :6] + u * home[side]).tolist())
            if elapsed >= duration:
                break
            await asyncio.sleep(1 / 30)
        q = await settle(arms, table, guard)
        (folder / "home.json").write_text(json.dumps(dict(goal=home.tolist(), measured=q.tolist())))
        print("JOINT HOME reached", np.rad2deg(q[:, :6]), "both enabled", BOTH, flush=True)
        controller = make_controller(pair)
        bounds = np.zeros((2, 7, 2))
        bounds[:, :6, 0], bounds[:, :6, 1] = pair.lo, pair.hi
        bounds[:, 6, 1] = 1
        previous = tail = None
        away = turn = 0
        last_target = baseline_height = None
        async with StreamingPolicyClient(
            "ws://127.0.0.1:18060", robot_id="piper-both-720p" if BOTH else "piper-left-720p"
        ) as client:
            await client.start(
                PROMPT,
                sampling=PRESETS["real"]["decode"],
                seed=13,
                camera_shapes=[(540, 960, 3), (360, 640, 3), (360, 640, 3)],
            )
            while True:
                q, raw_images = capture(cfg, arms)
                guard()
                # Same official image processing as the standard inference entry point.
                from ora.robot.cameras import model_input, resize_camera_rgb

                images = [
                    model_input(resize_camera_rgb(np.asarray(im), spec["render"]), spec["crop"], spec["zoom"])
                    for im, spec in zip(raw_images, PRESETS["real"]["camera_pipeline"], strict=True)
                ]
                if any(im.size != (1280, 720) for im in raw_images):
                    raise RuntimeError("Camera capture is not native 720p")
                s = pair.encode(q)
                seen = target(cfg, pair)
                if seen is not None:
                    last_target = seen
                    if baseline_height is None:
                        baseline_height = seen[2]
                if last_target is None:
                    raise RuntimeError("No target for initial rollout")
                prefix = folder / f"{turn:03}"
                for name, im in zip(("head", "left-wrist", "right-wrist"), images, strict=True):
                    from ora.robot.protocol import encode_jpeg_rgb

                    Path(f"{prefix}-{name}.jpg").write_bytes(encode_jpeg_rgb(im))
                result = await client.act(images, s)
                log_turn(folder / "policy.jsonl", turn, PROMPT, s, result)
                if result.actions is None:
                    print("Model ended episode", flush=True)
                    return
                actions = result.actions
                seed = canonical(q, pair.width) if tail is None else tail
                rows, _ = plan(controller, actions, s, seed, previous)
                if not BOTH:
                    rows[:, 7:] = canonical(initial, pair.width)[7:]
                errors = [
                    [
                        float(
                            np.linalg.norm(
                                pair.fk(side, row[side * 7 : side * 7 + 6])[:3, 3]
                                - s[side * 10 : side * 10 + 3]
                                - a[side * 10 : side * 10 + 3]
                            )
                            * 1000
                        )
                        for side in sides
                    ]
                    for row, a in zip(rows, actions, strict=True)
                ]
                Path(f"{prefix}.json").write_text(
                    json.dumps(
                        dict(
                            q=q.tolist(),
                            state=s.tolist(),
                            actions=actions.tolist(),
                            knots=rows.tolist(),
                            target=last_target.tolist(),
                            ik_errors_mm=errors,
                        )
                    )
                )
                print("TURN", turn, "IK residual mm", np.round(errors, 2), flush=True)
                preview = LinearChunkPlayback(
                    1 / 30 / 0.25, bounds.reshape(14, 2), canonical(q, pair.width), 0, speed=0.25
                )
                preview.enqueue(1, rows, 0)
                minimum = 1
                at = 0.0
                while preview.nq or preview.active_identity is not None:
                    row = preview.sample(at)
                    candidate = row.reshape(2, 7).copy()
                    candidate[:, 6] = pair.width * (1 - candidate[:, 6])
                    minimum = min(minimum, table.check(candidate))
                    at += 1 / 300
                print("TABLE PASS minimum mesh clearance mm", minimum * 1000, flush=True)
                before = min(np.linalg.norm(last_target[:2] - pair.fk(side, q[side, :6])[:2, 3]) for side in sides)
                engine = LinearChunkPlayback(
                    1 / 30 / 0.25, bounds.reshape(14, 2), canonical(q, pair.width), time.monotonic(), speed=0.25
                )
                now = time.monotonic()
                engine.enqueue(now, rows, now)
                feedback = []
                try:
                    while engine.nq or engine.active_identity is not None:
                        measured = guard()
                        table.check(measured)
                        row = engine.sample(time.monotonic())
                        for side in sides:
                            offset = side * 7
                            arms[side][0].move_j(row[offset : offset + 6].tolist())
                            arms[side][1].move_gripper_m(float(pair.width * (1 - row[offset + 6])), force=1.0)
                        feedback.append(measured.tolist())
                        engine.events.clear()
                        await asyncio.sleep(1 / 30)
                    measured = await settle(arms, table, guard)
                except Exception:
                    for side in sides:
                        arms[side][0].electronic_emergency_stop()
                    raise
                after = min(
                    np.linalg.norm(last_target[:2] - pair.fk(side, measured[side, :6])[:2, 3]) for side in sides
                )
                away = away + 1 if after > before else 0
                Path(f"{prefix}-executed.json").write_text(
                    json.dumps(
                        dict(
                            measured=measured.tolist(),
                            feedback=feedback,
                            before_mm=before * 1000,
                            after_mm=after * 1000,
                            away=away,
                        )
                    )
                )
                print(
                    "EXECUTED",
                    turn,
                    "distance mm",
                    before * 1000,
                    after * 1000,
                    "away",
                    away,
                    "grip mm",
                    measured[:, 6] * 1000,
                    flush=True,
                )
                previous, tail = rows[-2:]
                if away >= 3:
                    print("STOP three consecutive away chunks", flush=True)
                    return
                seen = target(cfg, pair)
                if (
                    seen is not None
                    and any(measured[side, 6] < 0.06 for side in sides)
                    and seen[2] > baseline_height + 0.02
                ):
                    if (
                        min(np.linalg.norm(seen[:2] - pair.fk(side, measured[side, :6])[:2, 3]) for side in sides)
                        < 0.07
                    ):
                        print("Target lifted; stopped for visual verification", flush=True)
                        return
                turn += 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["cube", "bottle"], default="cube")
    parser.add_argument("--arms", choices=["left", "both"], default="left")
    args = parser.parse_args()
    BOTH = args.arms == "both"
    TASK = args.task
    if TASK == "bottle":
        PROMPT = "夹起矿泉水瓶。" if BOTH else "用左臂夹起矿泉水瓶。"
    asyncio.run(main())
