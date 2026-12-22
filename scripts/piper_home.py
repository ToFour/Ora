"""Offline PiPER fit to the default YAM Home. No device access or motion commands."""

import argparse
import json
from pathlib import Path

import numpy as np
from omni_yam.kinematics import STATION_MJCF, package_root
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ora.robot.piper import PiperPair, site_config
from ora.robot.poses import HOME_Q
from ora.robot.yamctl import EefStateEncoder


def unit(v):
    return v / np.linalg.norm(v)


def joint_features(pair, i, q):
    frame = pair.bases[i]
    points = []
    for (mount, axis), angle in zip(pair.chains[i], q, strict=True):
        frame = frame @ mount
        points.append(frame[:3, 3])
        frame[:3, :3] = frame[:3, :3] @ Rotation.from_rotvec(axis * angle).as_matrix()
    # The joint 7 slide is along local -Y on the standard PiPER flange.
    return np.array([unit(points[2] - points[1]), unit(points[3] - points[2]), frame[:3, 2], -frame[:3, 1]]), np.array(
        points
    )


def solve(pair, i, target):
    # J2->J3, J3->J4, wrist roll axis and finger slide axis.
    # Neither tool offsets nor the TCP pose enter this objective.
    def residual(q):
        return (joint_features(pair, i, q)[0] - target).ravel()

    seeds = [
        [0, 25, -40, a, b, c]
        for a, b, c in [(0, 40, 0), (0, -40, 0), (70, -30, -90), (-70, 30, 90), (70, 30, -90), (-70, -30, 90)]
    ]
    fits = [least_squares(residual, np.deg2rad(seed), bounds=(pair.lo[i], pair.hi[i]), gtol=1e-12) for seed in seeds]
    return min(fits, key=lambda f: f.cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=Path, default=Path.home() / "code/Fast-RUA/station")
    args = parser.parse_args()
    cfg = site_config(args.site)
    pair = PiperPair(cfg)
    encoder = EefStateEncoder(package_root() / STATION_MJCF)
    reference = encoder.encode(HOME_Q)
    results = {"urdf": str(cfg["urdf"]), "yam_state": reference.tolist()}
    q = np.zeros((2, 7))
    q[:, 6] = pair.width
    for i, side in enumerate(("left", "right")):
        data = encoder.data
        points = np.array([data.joint(f"{side}_joint{j}").xanchor for j in range(1, 7)])
        target = np.array(
            [
                unit(points[2] - points[1]),
                unit(points[3] - points[2]),
                data.joint(f"{side}_joint6").xaxis,
                -data.joint(f"{side}_left_finger").xaxis,
            ]
        )
        fit = solve(pair, i, target)
        if not fit.success:
            raise RuntimeError(f"{side} joint fit failed: {fit.message}")
        features, actual = joint_features(pair, i, fit.x)
        site = data.site(f"{side}_grasp_site")
        tcp = pair.fk(i, fit.x)
        q[i, :6] = fit.x
        margin = np.minimum(fit.x - pair.lo[i], pair.hi[i] - fit.x)
        results[side] = dict(
            joints_deg=np.rad2deg(fit.x).tolist(),
            margin_deg=np.rad2deg(margin).tolist(),
            yam_points=[
                encoder.data.body(f"{side}_{name}").xpos.tolist()
                for name in ["arm"] + [f"link_{j}" for j in range(1, 7)]
            ]
            + [site.xpos.tolist()],
            piper_joints_m=actual.tolist(),
            direction_errors_deg=np.rad2deg(np.arccos(np.clip((features * target).sum(axis=1), -1, 1))).tolist(),
            elbow_error_mm=1000 * np.linalg.norm(actual[2] - points[2]),
            tcp_delta_mm=(1000 * (tcp[:3, 3] - site.xpos)).tolist(),
            rotation_error_deg=np.rad2deg(Rotation.from_matrix(tcp[:3, :3] @ site.xmat.reshape(3, 3).T).magnitude()),
        )
    state = pair.encode(q)
    results.update(piper_state=state.tolist(), opening_m=pair.width)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
