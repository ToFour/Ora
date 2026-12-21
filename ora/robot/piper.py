"""Standard PiPER pair. All transforms use metres and radians, left arm first."""

import json
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ora.robot.controllers import EefPoseController


def transform(xyzrpy):
    t = np.eye(4)
    t[:3, :3] = Rotation.from_euler("xyz", xyzrpy[3:]).as_matrix()
    t[:3, 3] = xyzrpy[:3]
    return t


def site_config(site, firmware="v183"):
    site = Path(site).expanduser()
    active = (site / "active").resolve(strict=True)
    setup = json.loads((site / "station.local.json").read_text())
    calib = json.loads((active / "calibration.json").read_text())
    head = json.loads((active / "head_to_table.json").read_text())
    life = calib["lifecycle"]
    if not (
        setup["station_id"] == calib["station_id"] == head["station_id"]
        and life["state"] == head["status"] == "active"
        and life["all_quality_gates_passed"]
        and head["all_quality_gates_passed"]
        and life["generated_at"] == head["generated_at"]
    ):
        raise ValueError("Station calibration mismatch")
    sides = ("left", "right")
    serials = [head["camera_serial"]] + [calib["arms"][a]["metadata"]["camera_serial"] for a in sides]
    if serials != [setup["camera_serials"][k] for k in ("head", "left_wrist", "right_wrist")]:
        raise ValueError("Camera binding mismatch")
    return dict(
        urdf=active / "dual_piper_calibrated.urdf",
        serials=serials,
        channels=[setup["can_interfaces"][a] for a in sides],
        firmware=firmware,
    )


def origin(joint):
    node = joint.find("origin")
    return transform(np.array((node.get("xyz") + " " + node.get("rpy")).split(), float))


class PiperPair:
    width = 0.070

    def __init__(self, cfg):
        root = ElementTree.parse(cfg["urdf"])
        self.bases, self.chains, self.tools, limits = [], [], [], []
        for arm in ("left", "right"):

            def joint(name):
                node = root.find(f"./joint[@name='{arm}_{name}']")
                if node is None:
                    raise ValueError(f"Missing {arm}_{name}")
                return node

            self.bases.append(origin(joint("mount")))
            self.tools.append(origin(joint("joint6_to_gripper_base")) @ origin(joint("calibrated_tcp_mount")))
            chain, bounds = [], []
            for i in range(1, 7):
                j = joint(f"joint{i}")
                if j.get("type") != "revolute":
                    raise ValueError("Expected six revolute joints per arm")
                chain.append((origin(j), np.array(j.find("axis").get("xyz").split(), float)))
                bounds.append([float(j.find("limit").get(k)) for k in ("lower", "upper")])
            self.chains.append(chain)
            limits.append(bounds)
        self.lo, self.hi = np.moveaxis(np.array(limits), -1, 0)
        # Map table +Y forward and +X right to Ora +X forward and -Y right.
        # Preserve the measured separation and relative height about the YAM midpoint.
        center = np.mean([b[:3, 3] for b in self.bases], axis=0)
        align = transform([0, 0, 0, 0, 0, -np.pi / 2])
        align[:3, 3] = [0.2525, 0, 0.780] - align[:3, :3] @ center
        self.table_to_ora = align
        self.bases = [align @ b for b in self.bases]

    def fk(self, side, joints):
        frame = self.bases[side]
        for (mount, axis), q in zip(self.chains[side], joints, strict=True):
            frame = frame @ mount
            frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis * q).as_matrix()
        return frame @ self.tools[side]

    def encode(self, q):
        q = np.asarray(q, float).reshape(2, 7)
        if not np.isfinite(q).all() or np.any(q[:, :6] < self.lo - 0.002) or np.any(q[:, :6] > self.hi + 0.002):
            raise ValueError("Invalid measured PiPER joint angles")
        state = []
        for side, row in enumerate(q):
            t = self.fk(side, row[:6])
            if not -0.001 <= row[6] <= self.width + 0.002:
                raise ValueError("Unexpected gripper width")
            state.extend([*t[:3, 3], *t[:3, :2].T.flatten(), np.clip(1 - row[6] / self.width, 0, 1)])
        return np.array(state, np.float32)

    def plan(self, q, actions, *, retime=False, steps=5):
        """Preview joint knots. Every delta uses the SAME observation anchor."""
        self.encode(q)
        actions = np.asarray(actions, float)
        if np.shape(actions) != (5, 20) or not np.isfinite(actions).all():
            raise ValueError("Expected five finite dual-arm EEF actions")
        if np.any((actions[:, [9, 19]] < 0) | (actions[:, [9, 19]] > 1)):
            raise ValueError("Invalid gripper action")
        if not 1 <= steps <= 5:
            raise ValueError("Invalid motion horizon")
        out = np.empty((steps, 2, 7))
        for side, row in enumerate(np.asarray(q).reshape(2, 7)):
            lo, hi = self.lo[side], self.hi[side]
            seed = np.clip(row[:6], lo, hi)
            anchor = self.fk(side, row[:6])
            rows = actions[:steps].reshape(steps, 2, 10)[:, side]
            deltas = [EefPoseController._rot6d_to_matrix(a[3:9], "action") for a in rows]
            # A stationary wrist at a singularity can otherwise rotate by tens of degrees.
            if np.max(np.linalg.norm(rows[:, :3], axis=1)) < 0.002 and np.max(
                Rotation.from_matrix(np.array(deltas)).magnitude()
            ) < np.deg2rad(1):
                out[:, side, :6] = seed
                out[:, side, 6] = self.width * (1 - rows[:, 9])
                continue
            for step, a in enumerate(rows):
                goal = anchor[:3, 3] + a[:3]
                rot = deltas[step] @ anchor[:3, :3]

                def error(x):
                    t = self.fk(side, x)
                    return np.r_[t[:3, 3] - goal, 0.1 * Rotation.from_matrix(t[:3, :3] @ rot.T).as_rotvec()]

                solution = least_squares(error, seed, bounds=(lo, hi), method="dogbox", max_nfev=40)
                e = solution.fun
                if (
                    not solution.success
                    or np.linalg.norm(e[:3]) > 0.002
                    or np.linalg.norm(e[3:]) > 0.00175
                    or (not retime and np.max(abs(solution.x - seed)) > 0.08)
                ):
                    raise ValueError(
                        f"Rejected IK arm={side} step={step}, position error {np.linalg.norm(e[:3]) * 1000:.2f} mm, "
                        f"rotation error {np.degrees(np.linalg.norm(e[3:]) * 10):.2f} deg, "
                        f"joint step {np.max(abs(solution.x - seed)):.3f} rad"
                    )
                seed = solution.x
                out[step, side] = np.r_[seed, self.width * (1 - a[9])]
        return out


def read_rgbd(serial):
    if not serial.isdecimal():
        raise ValueError("Expected numeric RealSense serial")
    with urlopen(f"http://127.0.0.1:8766/frame?serial={serial}", timeout=1) as response:
        packet = response.read(16_000_000)
    (n,) = struct.unpack_from("!I", packet)
    meta = json.loads(packet[4 : 4 + n])
    w, h = meta["width"], meta["height"]
    if meta["serial"] != serial or meta["rgb_encoding"] != "rgb8" or len(packet) != 4 + n + 5 * w * h:
        raise ValueError("Unexpected RGB-D frame")
    if meta["aligned_to"] != "color" or meta["depth_encoding"] != "16UC1":
        raise ValueError("Expected aligned depth")
    return (
        meta,
        Image.frombytes("RGB", (w, h), packet[4 + n : 4 + n + 3 * w * h]),
        np.frombuffer(packet, "<u2", w * h, 4 + n + 3 * w * h).reshape(h, w),
    )


def read_camera(serial):
    meta, image, _ = read_rgbd(serial)
    return meta["captured_monotonic"], image


@contextmanager
def station(cfg):
    from pyAgxArm import AgxArmFactory, ArmModel, create_agx_arm_config

    if (
        len(set(cfg["channels"])) != 2
        or len(cfg["channels"]) != 2
        or len(set(cfg["serials"])) != 3
        or len(cfg["serials"]) != 3
    ):
        raise ValueError("Expected two distinct CAN channels and three distinct cameras")
    arms = []
    with ExitStack() as stack:
        for channel in cfg["channels"]:
            arm = AgxArmFactory.create_arm(
                create_agx_arm_config(
                    robot=ArmModel.PIPER, firmeware_version=cfg["firmware"], interface="socketcan", channel=channel
                )
            )
            grip = arm.init_effector("agx_gripper")
            arm.connect()
            stack.callback(arm.disconnect)
            arms.append((arm, grip))
        time.sleep(0.25)
        yield arms


def measure(arms):
    rows = []
    for arm, grip in arms:
        j, g = arm.get_joint_angles(), grip.get_gripper_status()
        if any(x is None or not 0 <= time.time() - x.timestamp < 0.1 for x in (j, g)):
            raise RuntimeError("Missing or stale PiPER feedback")
        if g.msg.mode != "width":
            raise RuntimeError("Gripper must report width in metres")
        rows.append([*j.msg, g.msg.value])
    return np.array(rows, float)


def capture(cfg, arms):
    with ThreadPoolExecutor(3) as pool:
        frames = list(pool.map(read_camera, cfg["serials"]))
    q = measure(arms)
    stamps, images = zip(*frames)
    now = time.monotonic()
    if not all(0 <= now - t < 0.25 for t in stamps) or max(stamps) - min(stamps) > 0.1:
        raise RuntimeError("Stale or unsynchronized cameras")
    return q, images
