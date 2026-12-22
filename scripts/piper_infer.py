"""Run the official Ora streaming policy against a standard dual-PiPER station."""

import argparse
import asyncio
import json
import time
from pathlib import Path

import numpy as np

from ora.playground.presets import PRESETS
from ora.robot.cameras import model_input, resize_camera_rgb
from ora.robot.client import StreamingPolicyClient
from ora.robot.piper import PiperPair, capture, checked, make_controller, prepare_joint_mode, site_config, station
from ora.robot.yamctl import LinearChunkPlayback

PERIOD = 1 / 30
REAL = PRESETS["real"]


def observation(cfg, pair, arms):
    q, images = capture(cfg, arms)
    frames = [
        model_input(resize_camera_rgb(np.asarray(im), spec["render"]), spec["crop"], spec["zoom"])
        for im, spec in zip(images, REAL["camera_pipeline"], strict=True)
    ]
    return frames, pair.encode(q), q


def canonical(q, width):
    q = np.array(q).reshape(2, 7)
    q[:, 6] = np.clip(1 - q[:, 6] / width, 0, 1)
    return q.flatten()


def plan(controller, actions, state, seed, previous):
    stationary = controller.stationary_arm_mask(actions)
    rows = []
    for action in actions:
        target = controller.compute_joint_targets(seed, action, state, previous_seed_state=previous)
        rows.append(target)
        previous, seed = seed, target
    return np.stack(rows), stationary


async def playback(pair, arms, engine, starts):
    """Sample upstream first-order-hold playback on PiPER's 30 Hz CAN command clock."""
    deadline = time.monotonic()
    previous_q = previous_t = None
    while True:
        now = time.monotonic()
        measured = checked(arms)
        if engine.nq or engine.active_identity is not None:
            target = engine.sample(now).reshape(2, 7)
            if np.max(abs(measured[:, :6] - target[:, :6])) > 1.0:
                raise RuntimeError("PiPER follower separation above 1 rad")
            if previous_q is not None and np.max(abs(measured[:, :6] - previous_q)) > 6 * (now - previous_t):
                raise RuntimeError("PiPER measured speed above 6 rad/s")
            for (arm, gripper), row in zip(arms, target, strict=True):
                arm.move_j(row[:6].tolist())
                gripper.move_gripper_m(float(pair.width * (1 - row[6])))
            for identity, row, _, _ in engine.events:
                if row == 0 and identity in starts:
                    starts.pop(identity).set_result(None)
            engine.events.clear()
        previous_q, previous_t = measured[:, :6], now
        deadline = max(deadline + PERIOD, now + PERIOD / 2)
        await asyncio.sleep(max(0, deadline - time.monotonic()))


async def while_playing(awaitable, worker):
    if worker is None:
        return await awaitable
    task = asyncio.ensure_future(awaitable)
    try:
        await asyncio.wait((task, worker), return_when=asyncio.FIRST_COMPLETED)
        if worker.done():
            worker.result()
        return await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


def log_turn(path, index, prompt, state, turn):
    record = {
        "time_ns": time.time_ns(),
        "turn": index,
        "prompt": prompt,
        "state": np.asarray(state).tolist(),
        "reasoning": turn.reasoning,
        "actions": None if turn.actions is None else turn.actions.tolist(),
    }
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(record, ensure_ascii=False), file=stream)
    for message in turn.reasoning:
        print(f"[Ora {index}] {message}", flush=True)


async def run(args, cfg, pair, arms):
    model = make_controller(pair) if args.execute else None
    async with StreamingPolicyClient(args.model, robot_id="piper") as client:
        images, state, q = await asyncio.to_thread(observation, cfg, pair, arms)
        shapes = [img.shape for img in images]
        hello = client.hello
        if (
            hello["action_space_id"] != "xdof_bimanual_chunk_rel_eef_rot6d_measured_anchor"
            or hello.get("action_dim") != 20
            or hello.get("action_horizon") != 5
            or [tuple(s) for s in hello["camera_shapes"]] != shapes
        ):
            raise RuntimeError("Model server does not match the Ora real camera/action contract")
        if not client.jpeg:
            raise RuntimeError("Model server must support JPEG observations")
        await client.start(args.prompt, sampling=REAL["decode"], camera_shapes=shapes)
        log_path = Path("logs") / f"{client.session_id}.jsonl"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        print("Ora log", log_path.resolve(), flush=True)
        index = 0
        if args.execute:
            prepare_joint_mode(arms, cfg["speed_percent"])
        bounds = np.zeros((2, 7, 2))
        bounds[:, :6, 0] = pair.lo
        bounds[:, :6, 1] = pair.hi
        bounds[:, 6, 1] = 1
        engine = worker = None
        previous = tail = None
        starts = {}
        try:
            while True:
                turn = await while_playing(client.act(images, state), worker)
                await while_playing(asyncio.to_thread(log_turn, log_path, index, args.prompt, state, turn), worker)
                index += 1
                if turn.actions is None:
                    while engine is not None and (engine.nq or engine.active_identity is not None):
                        await while_playing(asyncio.sleep(PERIOD), worker)
                    break
                print(turn.actions, flush=True)
                if not args.execute:
                    break
                seed = canonical(q, pair.width) if tail is None else tail
                rows, stationary = await while_playing(
                    asyncio.to_thread(plan, model, turn.actions, state, seed, previous), worker
                )
                previous, tail = rows[-2:]
                now = time.monotonic()
                if engine is None:
                    current = canonical(checked(arms), pair.width)
                    engine = LinearChunkPlayback(PERIOD, bounds.reshape(14, 2), current, now)
                    worker = asyncio.create_task(playback(pair, arms, engine, starts))
                started = asyncio.get_running_loop().create_future()
                starts[now] = started
                engine.enqueue(now, rows, now, stationary_arms=stationary)
                await while_playing(started, worker)
                images, state, q = await while_playing(asyncio.to_thread(observation, cfg, pair, arms), worker)
        finally:
            if worker is not None:
                worker.cancel()
                await asyncio.gather(worker, return_exceptions=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path.home() / "code/Fast-RUA/station")
    parser.add_argument("--firmware", default="v183")
    parser.add_argument("--model", default="ws://127.0.0.1:18060", help="Official Ora WebSocket endpoint")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--prompt")
    args = parser.parse_args()
    if not args.probe and not args.prompt:
        parser.error("--prompt is required")
    cfg = site_config(args.site, args.firmware)
    pair = PiperPair(cfg)
    with station(cfg) as arms:
        if args.probe:
            images, state, q = observation(cfg, pair, arms)
            print("Model camera shapes", [im.shape for im in images], "measured", q, "state", state)
        else:
            asyncio.run(run(args, cfg, pair, arms))


if __name__ == "__main__":
    main()
