"""Run the official Ora streaming policy against a standard dual-PiPER station."""

import argparse
import asyncio
import hashlib
import html
import json
import queue
import struct
import threading
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np

from ora.playground.presets import PRESETS
from ora.robot.cameras import model_input, resize_camera_rgb
from ora.robot.client import StreamingPolicyClient
from ora.robot.piper import PiperPair, capture, checked, make_controller, prepare_joint_mode, site_config, station
from ora.robot.poses import PIPER_JOINT_HOME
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


def depth_target(cfg, pair, site, pixel):
    """Read a visible target point from aligned depth for progress reporting."""
    raw = urlopen(f"http://127.0.0.1:8766/frame?serial={cfg['serials'][0]}", timeout=2).read()
    (size,) = struct.unpack_from("!I", raw)
    meta = json.loads(raw[4 : 4 + size])
    w, h = meta["width"], meta["height"]
    x, y = pixel
    if not 4 <= x < w - 4 or not 4 <= y < h - 4:
        raise ValueError("Target pixel is outside the depth image")
    depth = np.frombuffer(raw, "<u2", w * h, 4 + size + 3 * w * h).reshape(h, w)
    patch = depth[y - 4 : y + 5, x - 4 : x + 5]
    valid = patch[patch > 0]
    if not len(valid):
        raise RuntimeError("No valid depth at the target point")
    head = json.loads((Path(site) / "active/head_to_table.json").read_text())
    z = float(np.median(valid)) * meta["depth_units_m"] * head["migration_delta"]["depth_scale_correction"]
    K = np.asarray(meta["K"])
    point = np.array([(x - K[0, 2]) / K[0, 0] * z, (y - K[1, 2]) / K[1, 1] * z, z, 1])
    return (pair.table_to_ora @ np.asarray(head["T_world_from_camera"]) @ point)[:3]


def plan(controller, actions, state, seed, previous):
    stationary = controller.stationary_arm_mask(actions)
    rows = []
    for action in actions:
        target = controller.compute_joint_targets(seed, action, state, previous_seed_state=previous)
        rows.append(target)
        previous, seed = seed, target
    return np.stack(rows), stationary


class PiperPlayback:
    """Single owner of the C player and policy writes to both CAN buses."""

    def __init__(self, pair, arms, bounds, current, table=None, *, floor=None):
        self.loop = asyncio.get_running_loop()
        self.failure = self.loop.create_future()
        self.width, self.arms, self.table = pair.width, arms, table
        self.engine = LinearChunkPlayback(PERIOD, bounds.reshape(14, 2), current, time.monotonic())
        self.floor = floor
        self.last_sent = [None, None]
        self.blocked = [0, 0]
        self.limited = [(False, False), (False, False)]
        self.arm_writes = [0, 0]
        self.grip_writes = [0, 0]
        self.grip_limits = [0, 0]
        self.pending = queue.SimpleQueue()
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, name="piper-control")
        self.count = 0
        self.max_gap = 0.0
        self.first = self.last = None
        self.error = None
        self.thread.start()

    def submit(self, rows, stationary):
        # Only one unstarted chunk: the producer waits for row zero before observing again.
        started = self.loop.create_future()
        self.finished = self.loop.create_future()
        self.pending.put((rows, stationary, started, self.finished))
        return started

    @staticmethod
    def _notify(future):
        if not future.done():
            future.set_result(None)

    def _run(self):
        try:
            self._control()
        except BaseException as exc:
            self.error = exc
            self.loop.call_soon_threadsafe(self.failure.set_result, exc)

    def _control(self):
        engine = self.engine
        signals = {}
        identity = 0
        while not self.stop.is_set():
            measured = checked(self.arms)
            if self.table is not None:
                try:
                    self.table.check(measured)
                except Exception:
                    for arm, _ in self.arms:
                        arm.electronic_emergency_stop()
                    raise
            try:
                rows, stationary, started, finished = self.pending.get_nowait()
            except queue.Empty:
                pass
            else:
                identity += 1
                signals[identity] = (started, finished)
                engine.enqueue(identity, rows, time.monotonic(), stationary_arms=stationary)
            if engine.nq or engine.active_identity is not None:
                now = time.monotonic()
                target = engine.sample(now).reshape(2, 7)
                if self.stop.is_set():
                    break
                for side, ((arm, gripper), row) in enumerate(zip(self.arms, target, strict=True)):
                    goal = row.copy()
                    goal[6] = self.width * (1 - row[6])
                    joints, width = goal[:6], goal[6]
                    last = self.last_sent[side]
                    if self.floor is not None:
                        joints, width = self.floor.limit(side, measured[side], last, goal)
                        arm_limited = joints is None or not np.array_equal(joints, self.floor.joint_command(goal[:6]))
                        grip_limited = width is None or width != round(goal[6] * 1e6) / 1e6
                        self.blocked[side] += int(arm_limited)
                        self.grip_limits[side] += int(grip_limited)
                        if self.limited[side] != (arm_limited, grip_limited):
                            self.limited[side] = (arm_limited, grip_limited)
                            self.loop.call_soon_threadsafe(self._report_floor, side, arm_limited, grip_limited)
                    if self.stop.is_set():
                        return
                    sent = measured[side].copy() if last is None else last.copy()
                    if joints is not None:
                        arm.move_j(joints.tolist())
                        sent[:6] = joints
                        self.arm_writes[side] += 1
                    if width is not None:
                        gripper.move_gripper_m(float(width))
                        sent[6] = width
                        self.grip_writes[side] += 1
                    self.last_sent[side] = sent
                if self.first is None:
                    self.first = now
                if self.last is not None:
                    self.max_gap = max(self.max_gap, now - self.last)
                self.last = now
                self.count += 1
                for key, row, count, _ in engine.events:
                    if row == 0:
                        self.loop.call_soon_threadsafe(self._notify, signals[key][0])
                    elif row == count:
                        self.loop.call_soon_threadsafe(self._notify, signals.pop(key)[1])
                engine.events.clear()
            # Same post-tick wait as yam_real._loop. Idle drives hold their last target.
            self.stop.wait(0.002)

    @staticmethod
    def _report_floor(side, arm_limited, grip_limited):
        arm = ("左臂", "右臂")[side]
        limited = ("手臂" if arm_limited else "") + ("夹爪" if grip_limited else "")
        print(f"[5 mm] {arm} " + (f"{limited}限幅，推理继续" if limited else "解除限幅"), flush=True)

    def close(self):
        self.stop.set()
        self.thread.join()  # the station must outlive all SDK writes
        elapsed = self.last - self.first if self.count > 1 else 0
        print(
            "PiPER playback",
            dict(
                writes_per_arm=self.arm_writes,
                gripper_writes=self.grip_writes,
                arm_limits=self.blocked,
                gripper_limits=self.grip_limits,
                sample_mean_hz=round((self.count - 1) / elapsed, 1) if elapsed else 0,
                longest_gap_ms=round(self.max_gap * 1000, 2),
                underflows=self.engine.underflows,
            ),
            flush=True,
        )
        if self.error is not None:
            raise self.error


async def while_playing(awaitable, worker):
    if worker is None:
        return await awaitable
    task = asyncio.ensure_future(awaitable)
    try:
        await asyncio.wait((task, worker.failure), return_when=asyncio.FIRST_COMPLETED)
        if worker.failure.done():
            raise worker.failure.result()
        return await task
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)


class OraTranscript:
    """Mirror server text as received, even when interrupted before the next action."""

    def __init__(self, path, prompt):
        self.path = path
        self.index = 0
        self.in_message = False
        self.path.write_text(f"Prompt: {prompt}\n", encoding="utf-8")
        print("Ora text log", path.resolve(), flush=True)
        print("Prompt:", prompt, flush=True)

    def __call__(self, fragment):
        if fragment == "":
            return
        if fragment is None and not self.in_message:
            return
        prefix = "" if self.in_message else f"[Ora {self.index}] "
        text = prefix + ("\n" if fragment is None else fragment)
        self.in_message = fragment is not None
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(text)
        print(text, end="", flush=True)


class OraRecording:
    """Keep one set of the transmitted JPEGs per turn, including text-only retries."""

    cameras = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")

    def __init__(self, log_path, prompt):
        self.root = log_path.parent / "recordings" / log_path.stem
        self.root.mkdir(parents=True, exist_ok=False)
        self.index = 0
        self.observation = None
        log_path.touch()
        for path in (log_path, log_path.with_suffix(".reasoning.txt"), log_path.with_suffix(".config.json")):
            (self.root / path.name).hardlink_to(path)
        self.page = self.root / "index.html"
        self.page.write_text(
            '<!doctype html><meta charset="utf-8"><title>Ora recording</title>'
            "<style>body{font:16px system-ui;margin:3%;background:#14171b;color:#eee}"
            "section{display:grid;grid-template-columns:3fr 2fr 2fr;gap:8px}img{width:100%}"
            "pre{white-space:pre-wrap}a{color:#8cd}</style>"
            f"<h1>{html.escape(prompt)}</h1><p>头部 · 左腕 · 右腕</p>\n",
            encoding="utf-8",
        )
        print("Ora recording", self.page.resolve(), flush=True)

    def capture(self, payload):
        folder = self.root / f"{self.index:06d}"
        folder.mkdir()
        paths = {}
        for camera, jpeg in zip(self.cameras, payload["images"], strict=True):
            path = folder / f"{camera}.jpg"
            path.write_bytes(jpeg)
            paths[camera] = path.relative_to(self.root).as_posix()
        self.observation = dict(
            observation_seq=payload["observation_seq"], capture_time_ns=payload["capture_time_ns"], images=paths
        )

    def append(self, record):
        index = record["turn"]
        folder = self.root / f"{index:06d}"
        (folder / "turn.json").write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
        text = html.escape("\n".join(record["reasoning"]))
        images = "".join(
            f'<img loading="lazy" src="{path}" alt="{camera}">' for camera, path in record["images"].items()
        )
        with self.page.open("a", encoding="utf-8") as page:
            print(
                f'<article id="turn-{index}"><h2><a href="{index:06d}/turn.json">Ora {index}</a></h2>'
                f"<section>{images}</section><pre>{text}</pre></article>",
                file=page,
            )


def log_turn(path, index, prompt, state, turn, *, streamed=False, recording=None):
    record = {
        "time_ns": time.time_ns(),
        "turn": index,
        "prompt": prompt,
        "state": np.asarray(state).tolist(),
        "reasoning": turn.reasoning,
        "actions": None if turn.actions is None else turn.actions.tolist(),
    }
    if recording is not None:
        record.update(recording.observation)
        recording.append(record)
    with path.open("a", encoding="utf-8") as stream:
        print(json.dumps(record, ensure_ascii=False), file=stream)
    if not streamed:
        for message in turn.reasoning:
            print(f"[Ora {index}] {message}", flush=True)


async def return_to_joint_home(arms, *, duration=10.0, settle_timeout=10.0, table=None):
    """Move both arms to the agreed joint Home and then fully open both grippers."""
    start = checked(arms)
    if table is not None:
        for u in np.linspace(0, 1, 301):
            q = start.copy()
            q[:, :6] = (1 - u) * start[:, :6] + u * PIPER_JOINT_HOME
            table.check(q)
    print("Returning both arms to joint-aligned Home", flush=True)
    began = time.monotonic()
    while True:
        now = time.monotonic()
        u = min((now - began) / duration, 1.0)
        u = u * u * (3 - 2 * u)
        checked(arms)
        target = (1 - u) * start[:, :6] + u * PIPER_JOINT_HOME
        for (arm, _), row in zip(arms, target, strict=True):
            arm.move_j(row.tolist())
        if u >= 1:
            break
        await asyncio.sleep(PERIOD)
    # Confirms Home completion without an in-motion tracking cutoff.
    deadline = time.monotonic() + settle_timeout
    stable_since = None
    previous = checked(arms)
    while True:
        measured = checked(arms)
        now = time.monotonic()
        at_home = np.max(abs(measured[:, :6] - PIPER_JOINT_HOME)) <= 0.01
        stopped = np.max(abs(measured[:, :6] - previous[:, :6])) <= 0.001
        stable_since = (now if stable_since is None else stable_since) if at_home and stopped else None
        if stable_since is not None and now - stable_since >= 0.5:
            print("Joint-aligned Home reached", flush=True)
            break
        if now >= deadline:
            raise RuntimeError("PiPER did not reach and settle at joint-aligned Home")
        previous = measured
        await asyncio.sleep(PERIOD)

    width = PiperPair.width
    if table is not None:
        for opening in np.linspace(measured[:, 6], width, 31):
            q = measured.copy()
            q[:, 6] = opening
            table.check(q)
    for _, grip in arms:
        grip.move_gripper_m(width)
    deadline = time.monotonic() + settle_timeout
    stable_since = None
    while True:
        await asyncio.sleep(PERIOD)
        measured = checked(arms)
        now = time.monotonic()
        # Physical full-open feedback is typically 69–70 mm for a 70 mm command.
        opened = np.all(measured[:, 6] >= width - 0.002)
        stable_since = (now if stable_since is None else stable_since) if opened else None
        if stable_since is not None and now - stable_since >= 0.5:
            print("Home grippers fully open", flush=True)
            return dict(
                start=start.tolist(), goal=PIPER_JOINT_HOME.tolist(), gripper_goal_m=width, measured=measured.tolist()
            )
        if now >= deadline:
            raise RuntimeError(f"Home grippers did not fully open: {measured[:, 6] * 1000} mm")


def make_floor(pair, cfg):
    from ora.robot.piper_table import PiperFloor

    return PiperFloor(pair, cfg)


async def run(args, cfg, pair, arms):
    model = make_controller(pair) if args.execute else None
    table = playback_table = floor = None
    if args.execute and getattr(args, "table_check", False):
        from ora.robot.piper_table import PiperTable

        table = PiperTable(pair, cfg)
        playback_table = PiperTable(pair, cfg)
        print("Table plane world Z", table.height, "m", flush=True)
    elif args.execute:
        floor = make_floor(pair, cfg)
        print("PiPER minimum TCP and gripper world Z (m)", floor.height + floor.margin, flush=True)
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
        transcript = OraTranscript(log_path.with_suffix(".reasoning.txt"), args.prompt)
        client.on_text = transcript
        metadata = dict(
            urdf=str(cfg["urdf"]),
            urdf_sha256=hashlib.sha256(Path(cfg["urdf"]).read_bytes()).hexdigest(),
            table_world_z_m=float(pair.table_to_ora[2, 3]),
            camera_shapes=shapes,
            table_check=getattr(args, "table_check", False),
            floor_margin_m=floor.margin if floor is not None else None,
            away_target_pixel=getattr(args, "away_target_pixel", None),
        )
        log_path.with_suffix(".config.json").write_text(json.dumps(metadata, indent=2))
        print("Loaded PiPER URDF", metadata, flush=True)
        recording = None
        if getattr(args, "recording", False):
            from ora.robot.piper_recording import CameraVideos

            recording = OraRecording(log_path, args.prompt)
            client.on_observation = recording.capture
            args.camera_videos = CameraVideos(recording.root, cfg["serials"], args.prompt)

            def record_text(fragment):
                args.camera_videos.text(transcript.index, fragment)
                transcript(fragment)

            client.on_text = record_text
        index = 0
        ui = getattr(args, "ui", None)
        if ui:
            ui.attach(client)
        if args.execute:
            if ui:
                ui.status = "双臂回 Home · 张开夹爪"
            prepare_joint_mode(arms, cfg["speed_percent"])
            home = await return_to_joint_home(arms, table=table if table is not None else floor)
            log_path.with_suffix(".home.json").write_text(json.dumps(home, ensure_ascii=False, indent=2))
            images, state, q = await asyncio.to_thread(observation, cfg, pair, arms)
        target = None
        away = 0
        if args.execute and getattr(args, "away_target_pixel", None) is not None:
            target = await asyncio.to_thread(depth_target, cfg, pair, args.site, args.away_target_pixel)
            log_path.with_suffix(".target.json").write_text(
                json.dumps(dict(pixel=args.away_target_pixel, world_point=target.tolist()), indent=2)
            )
            print("Away-check target world point", target, flush=True)
        bounds = np.zeros((2, 7, 2))
        bounds[:, :6, 0] = pair.lo
        bounds[:, :6, 1] = pair.hi
        bounds[:, 6, 1] = 1
        worker = None
        previous = tail = None
        seen_blocks = [0, 0]
        try:
            while True:
                transcript.index = index
                if recording is not None:
                    recording.index = index
                if ui:
                    if ui.message:
                        await while_playing(ui.chat(client, images, state, transcript), worker)
                        images, state, q = await while_playing(asyncio.to_thread(observation, cfg, pair, arms), worker)
                        previous = tail = None
                    ui.begin(index)
                turn = await while_playing(client.act(images, state), worker)
                if ui and turn.actions is not None:
                    ui.chunk()
                await while_playing(
                    asyncio.to_thread(
                        log_turn, log_path, index, args.prompt, state, turn, streamed=True, recording=recording
                    ),
                    worker,
                )
                index += 1
                if turn.actions is None:
                    if worker is not None:
                        await while_playing(worker.finished, worker)
                    break
                if not args.execute:
                    break
                if target is not None:
                    active = int(np.argmax([np.linalg.norm(turn.actions[:, i : i + 3], axis=1).max() for i in (0, 10)]))
                    before = float(np.linalg.norm(pair.fk(active, q[active, :6])[:2, 3] - target[:2]))
                if worker is not None and worker.blocked != seen_blocks:
                    # Do not seed IK from a virtual target the arm never received.
                    seen_blocks = worker.blocked.copy()
                    previous = tail = None
                    seed = canonical(checked(arms), pair.width)
                else:
                    seed = canonical(q, pair.width) if tail is None else tail
                actions = floor.project(turn.actions, state) if floor is not None else turn.actions
                rows, stationary = await while_playing(
                    asyncio.to_thread(plan, model, actions, state, seed, previous), worker
                )
                if table is not None:
                    measured = checked(arms)
                    clearance = await while_playing(asyncio.to_thread(table.check_path, measured, rows), worker)
                    print("Table/inter-arm check passed, minimum clearance mm", clearance * 1000, flush=True)
                previous, tail = rows[-2:]
                if worker is None:
                    current = canonical(checked(arms), pair.width)
                    worker = PiperPlayback(pair, arms, bounds, current, playback_table, floor=floor)
                await while_playing(worker.submit(rows, stationary), worker)
                images, state, q = await while_playing(asyncio.to_thread(observation, cfg, pair, arms), worker)
                if target is not None:
                    after = float(np.linalg.norm(pair.fk(active, q[active, :6])[:2, 3] - target[:2]))
                    away = away + 1 if after > before else 0
                    progress = dict(
                        turn=index - 1,
                        arm=("left", "right")[active],
                        before_mm=1000 * before,
                        after_mm=1000 * after,
                        consecutive_away=away,
                    )
                    with log_path.with_suffix(".progress.jsonl").open("a") as stream:
                        print(json.dumps(progress), file=stream)
                    print("Target progress", progress, flush=True)
                    if away >= 3:
                        print("Stopped after three consecutive away chunks", flush=True)
                        break
        finally:
            if worker is not None:
                worker.close()


def parse_args(argv=None, *, supervised=False):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path.home() / "code/Fast-RUA/station")
    parser.add_argument("--firmware", default="v183")
    parser.add_argument("--model", default="ws://127.0.0.1:18060", help="Official Ora WebSocket endpoint")
    parser.add_argument("--probe", action="store_true")
    parser.add_argument("--execute", action="store_true", help="Home both arms, then execute the policy")
    parser.set_defaults(table_check=supervised, away_target_pixel=None)
    if supervised:
        parser.add_argument(
            "--away-target-pixel",
            nargs=2,
            type=int,
            metavar=("X", "Y"),
            help="Target pixel in native head RGB for three-consecutive-away stopping",
        )
    parser.add_argument(
        "--recording", action="store_true", help="Save continuous camera videos, timed text and model inputs/actions"
    )
    parser.add_argument("--prompt")
    args = parser.parse_args(argv)
    if args.probe and args.recording:
        parser.error("--probe does not run inference and cannot record model inputs")
    if supervised and args.execute and not args.probe and args.away_target_pixel is None:
        parser.error("checked execution requires --away-target-pixel X Y")
    if not args.probe and not args.prompt:
        parser.error("--prompt is required")
    return args


def main(*, supervised=False):
    args = parse_args(supervised=supervised)
    cfg = site_config(args.site, args.firmware)
    pair = PiperPair(cfg)
    with station(cfg) as arms:
        if args.probe:
            images, state, q = observation(cfg, pair, arms)
            print("Model camera shapes", [im.shape for im in images], "measured", q, "state", state)
        else:
            try:
                asyncio.run(run(args, cfg, pair, arms))
            finally:
                if getattr(args, "camera_videos", None) is not None:
                    args.camera_videos.close()


if __name__ == "__main__":
    main()
