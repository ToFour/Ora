"""Standard PiPER pair. All transforms use metres and radians, left arm first."""

import hashlib
import json
import logging
import struct
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from pathlib import Path
from urllib.request import urlopen
from xml.etree import ElementTree

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

PIPER_URDF = Path(__file__).parent / "models" / "piper" / "piper-ora.urdf"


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
    extrinsics = json.loads(PIPER_URDF.with_suffix(".extrinsics.json").read_text())
    source = active / "dual_piper_calibrated.urdf"
    if hashlib.sha256(source.read_bytes()).hexdigest() != extrinsics["source_sha256"]:
        raise ValueError("Calibration changed. Rebuild with python -m scripts.build_piper_ora " + str(source))
    if hashlib.sha256(PIPER_URDF.read_bytes()).hexdigest() != extrinsics["urdf_sha256"]:
        raise ValueError("PiPER Ora URDF and extrinsics do not match")
    return dict(
        urdf=PIPER_URDF,
        serials=serials,
        channels=[setup["can_interfaces"][a] for a in sides],
        firmware=firmware,
        speed_percent=int(setup["can_speed_percent"]),
    )


def origin(joint):
    node = joint.find("origin")
    return transform(np.array((node.get("xyz") + " " + node.get("rpy")).split(), float))


class PiperPair:
    width = 0.070

    def __init__(self, cfg):
        root = ElementTree.parse(cfg["urdf"])
        self.bases, self.chains, self.tools, limits = [], [], [], []
        if root.getroot().get("name") != "piper_ora":
            raise ValueError("Expected piper-ora.urdf in Ora world and tool coordinates")
        table = root.find("./joint[@name='piper_table_mount']")
        if table is None:
            raise ValueError("Missing piper_table_mount in Ora URDF")
        self.table_to_ora = origin(table)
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
        # Standard PiPER limits from pyAgxArm api/constants.py. Intersect with the URDF.
        sdk_lo, sdk_hi = np.deg2rad([[-150, 0, -170, -100, -70, -170], [150, 180, 0, 100, 70, 170]])
        self.lo = np.maximum(self.lo, sdk_lo)
        self.hi = np.minimum(self.hi, sdk_hi)

    def fk(self, side, joints):
        frame = self.bases[side]
        for (mount, axis), q in zip(self.chains[side], joints, strict=True):
            frame = frame @ mount
            frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis * q).as_matrix()
        return frame @ self.tools[side]

    def encode(self, q):
        q = np.asarray(q, float).reshape(2, 7)
        if not np.isfinite(q).all():
            raise ValueError("Nonfinite measured PiPER joint angles")
        # FK encodes actual feedback, including excursions beyond nominal limits.
        # Joint targets retain the URDF/SDK bounds in the IK model and controller.
        outside = np.argwhere((q[:, :6] < self.lo) | (q[:, :6] > self.hi))
        if len(outside):
            details = [
                dict(
                    arm=("left", "right")[side],
                    joint=int(joint + 1),
                    measured_deg=float(np.rad2deg(q[side, joint])),
                    limits_deg=np.rad2deg([self.lo[side, joint], self.hi[side, joint]]).tolist(),
                )
                for side, joint in outside
            ]
            logging.getLogger(__name__).warning(
                "Measured joints outside nominal limits, encoding actual feedback %s", details
            )
        state = []
        for side, row in enumerate(q):
            t = self.fk(side, row[:6])
            if not -0.001 <= row[6] <= self.width + 0.002:
                raise ValueError("Unexpected gripper width")
            state.extend([*t[:3, 3], *t[:3, :2].T.flatten(), np.clip(1 - row[6] / self.width, 0, 1)])
        return np.array(state, np.float32)


def read_camera(serial):
    if not serial.isdecimal():
        raise ValueError("Expected numeric RealSense serial")
    with urlopen(f"http://127.0.0.1:8766/frame?serial={serial}", timeout=3) as response:
        packet = response.read(16_000_000)
    (n,) = struct.unpack_from("!I", packet)
    meta = json.loads(packet[4 : 4 + n])
    w, h = meta["width"], meta["height"]
    if meta["serial"] != serial or meta["rgb_encoding"] != "rgb8" or len(packet) != 4 + n + 5 * w * h:
        raise ValueError("Unexpected RGB-D frame")
    return meta["captured_monotonic"], Image.frombytes("RGB", (w, h), packet[4 + n : 4 + n + 3 * w * h])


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
    return q, tuple(image for _, image in frames)


def make_controller(pair):
    """Build the two calibrated PiPER chains in the official virtual-leader controller."""
    import mujoco

    from ora.robot.controllers import VirtualLeaderEefController

    def values(a):
        return " ".join(map(str, a))

    def pose(frame):
        return dict(
            pos=values(frame[:3, 3]), quat=values(Rotation.from_matrix(frame[:3, :3]).as_quat(scalar_first=True))
        )

    xml = ElementTree.Element("mujoco")
    ElementTree.SubElement(xml, "compiler", angle="radian")
    world = ElementTree.SubElement(xml, "worldbody")
    names = []
    for side, (base, chain, tool) in enumerate(zip(pair.bases, pair.chains, pair.tools, strict=True)):
        body = ElementTree.SubElement(world, "body", **pose(base))
        for index, (mount, axis) in enumerate(chain):
            body = ElementTree.SubElement(body, "body", **pose(mount))
            name = f"arm{side}_joint{index}"
            names.append(name)
            ElementTree.SubElement(
                body, "joint", name=name, axis=values(axis), range=values([pair.lo[side, index], pair.hi[side, index]])
            )
            ElementTree.SubElement(body, "geom", type="sphere", size=".01", contype="0", conaffinity="0")
        ElementTree.SubElement(body, "site", name=f"tcp{side}", **pose(tool))
    model = mujoco.MjModel.from_xml_string(ElementTree.tostring(xml, encoding="unicode"))
    return VirtualLeaderEefController(model, names, ("tcp0", "tcp1"), continuity_cost=0.2)


def checked(arms, *, preparing=False):
    modes = (1, 0xFF) if preparing else (1,)
    for side, (arm, grip) in zip(("left", "right"), arms, strict=True):
        status = arm.get_arm_status()
        g = grip.get_gripper_status()
        if any(x is None or not 0 <= time.time() - x.timestamp < 0.1 for x in (status, g)):
            raise RuntimeError(f"{side} PiPER status missing or stale")
        m = status.msg
        if (
            m.arm_status != 0
            or m.ctrl_mode != 1
            or m.mode_feedback not in modes
            or arm.get_joints_enable_status_list() != [True] * 6
            or not g.msg.foc_status.driver_enable_status
            or g.msg.foc_status.driver_error_status
        ):
            raise RuntimeError(f"{side} PiPER unexpected controller status {m}")
    q = measure(arms)
    if not np.isfinite(q).all():
        raise RuntimeError("Nonfinite feedback")
    return q


def prepare_joint_mode(arms, speed_percent):
    """Set SDK speed, then request joint mode before sending any position target."""
    checked(arms, preparing=True)
    for arm, _ in arms:
        # The SDK sends 0xFF for the speed-only command. Some firmware echoes it.
        arm.set_speed_percent(speed_percent)
        arm.set_motion_mode("j")
    deadline = time.monotonic() + 0.5
    while True:
        checked(arms, preparing=True)
        if all((status := arm.get_arm_status()) is not None and status.msg.mode_feedback == 1 for arm, _ in arms):
            checked(arms)
            return
        if time.monotonic() >= deadline:
            raise RuntimeError("PiPER did not acknowledge MOVE_J after setting speed")
        time.sleep(0.01)
