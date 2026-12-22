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

ROT_WEIGHT = 0.15  # metres per radian in the fit objective


def solve(pair, i, p, R):
    lo, hi = pair.lo[i], pair.hi[i]

    def residual(q):
        t = pair.fk(i, q)
        return np.r_[t[:3, 3] - p, ROT_WEIGHT * Rotation.from_matrix(t[:3, :3] @ R.T).as_rotvec()]

    seeds = [
        [0, 25, -40, a, b, c]
        for a, b, c in [(0, 40, 0), (0, -40, 0), (70, -30, -90), (-70, 30, 90), (70, 30, -90), (-70, -30, 90)]
    ]
    fits = [least_squares(residual, np.deg2rad(seed), bounds=(lo, hi), gtol=1e-12) for seed in seeds]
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
        site = encoder.data.site(f"{side}_grasp_site")
        fit = solve(pair, i, site.xpos, site.xmat.reshape(3, 3))
        if not fit.success or np.linalg.norm(fit.fun) > 1e-6:
            raise RuntimeError(f"No exact Home fit for {side}: {fit.message}, residual {fit.fun}")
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
            position_error_mm=1000 * np.linalg.norm(fit.fun[:3]),
            rotation_error_deg=np.rad2deg(np.linalg.norm(fit.fun[3:]) / ROT_WEIGHT),
        )
    state = pair.encode(q)
    np.testing.assert_allclose(state, reference, atol=1e-6, rtol=0)
    results.update(piper_state=state.tolist(), opening_m=pair.width)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
