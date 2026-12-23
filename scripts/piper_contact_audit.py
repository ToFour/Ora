"""Compare saved stationary PiPER CAN feedback to measured contact heights offline.

Run with python -m scripts.piper_contact_audit /path/to/contact_cases.json.
Each manifest entry has name, file (relative raw CAN JSON), and height_mm
([can0, can1], null for an arm without a known contact). Use one calibration
epoch per manifest. No SDK connection, robot commands or model writes.
"""

import argparse
import hashlib
import json
import struct
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from ora.robot.piper import PIPER_URDF, PiperPair
from ora.robot.piper_table import PiperFloor


def decode_static(raw, side):
    """Decode 0x2A5..7 millidegrees, 0x2A8 micrometres and 0x2A3 flange Z."""
    streams = [raw[f"can{side}{hex(i)}"] for i in (0x2A5, 0x2A6, 0x2A7, 0x2A8, 0x2A3)]
    if not all(streams):
        raise ValueError("Missing feedback frames")
    start = max(stream[0][0] for stream in streams)
    stop = min(stream[-1][0] for stream in streams)
    if not np.isfinite([start, stop]).all() or stop <= start:
        raise ValueError("No overlapping CAN observations")
    frames = [
        np.array([struct.unpack(">ii", bytes.fromhex(payload)) for t, payload in stream if start <= t <= stop])
        for stream in streams
    ]
    if min(map(len, frames)) < 2:
        raise ValueError("Insufficient overlapping samples")
    # A median from a moving arm can describe a configuration that never occurred.
    # These tolerances select stationary calibration records only.
    spans = np.concatenate([np.ptp(f.astype(float), axis=0) for f in frames])
    if spans[:6].max() > 50 or spans[6] > 200 or spans[8] > 500:
        raise ValueError("Moving contact sample")
    values = np.concatenate([np.median(f, axis=0) for f in frames])
    row = np.r_[np.deg2rad(values[:6] / 1000), values[6] / 1e6]
    return row, dict(
        samples=[len(s) for s in streams],
        overlap_s=stop - start,
        joint_span_deg=max(spans[:6]) / 1000,
        width_span_mm=spans[6] / 1000,
        reported_flange_z_mm=values[8] / 1000,
    )


def heights(floor, side, row):
    # The guard also checks the TCP. Physical contact uses only the three meshes.
    planes = floor._at(side, row[:6])
    return planes[0][0] * 1000, floor._low(planes[1:], row[6]) * 1000


def compare(floor, side, samples):
    """Compare one-parameter hypotheses. A good fit does not identify a joint."""
    rows = np.stack([r for r, _ in samples])
    target = np.array([h for _, h in samples])
    nominal = np.array([heights(floor, side, row)[1] for row in rows]) - target
    results = {}
    for index, label in ((None, "world_z_mm"), (1, "j2_deg"), (2, "j3_deg")):

        def residual(x):
            if index is None:
                return nominal + x
            trial = rows.copy()
            trial[:, index] += np.deg2rad(x)
            return np.array([heights(floor, side, row)[1] for row in trial]) - target

        def fit(mask):
            if index is None:
                return -float(np.mean(nominal[mask]))
            return float(least_squares(lambda x: residual(x[0])[mask], [0.0], bounds=(-15, 15)).x[0])

        n = len(rows)
        x = fit(np.ones(n, dtype=bool))
        errors = residual(x)
        held_out = [residual(fit(np.arange(n) != i))[i] for i in range(n)] if n >= 3 else []
        results[label] = dict(
            offset=x,
            error_mm=errors.tolist(),
            rms_mm=float(np.sqrt(np.mean(errors**2))),
            leave_one_out_mm=held_out,
        )
    return results


def audit(manifest, urdf=PIPER_URDF):
    cfg = {"urdf": urdf}
    pair = PiperPair(cfg)
    floor = PiperFloor(pair, cfg)
    report = dict(
        urdf_sha256=hashlib.sha256(urdf.read_bytes()).hexdigest(),
        table_world_z_mm=floor.height * 1000,
        error_definition="lowest gripper mesh Z above table minus known contact height (mm)",
        arms={},
    )
    cases = json.loads(manifest.read_text())
    if not cases or len({c["name"] for c in cases}) != len(cases):
        raise ValueError("Expected uniquely named contact cases")
    for side, name in enumerate(("left", "right")):
        records, samples = [], []
        for case in cases:
            if len(case["height_mm"]) != 2:
                raise ValueError("Specify left and right heights, using null for unknown")
            h = case["height_mm"][side]
            if h is None:
                continue
            if not np.isfinite(h) or h < 0:
                raise ValueError("Invalid reference height")
            raw = json.loads((manifest.parent / case["file"]).read_text())
            row, info = decode_static(raw, side)
            if not 0 <= row[6] <= pair.width + 0.002:
                raise ValueError("Invalid gripper opening")
            tcp = pair.fk(side, row[:6])
            flange = np.linalg.inv(pair.bases[side]) @ tcp @ np.linalg.inv(pair.tools[side])
            tcp_z, mesh_z = heights(floor, side, row)
            records.append(
                dict(
                    name=case["name"],
                    height_mm=h,
                    angles_deg=np.degrees(row[:6]).tolist(),
                    opening_mm=row[6] * 1000,
                    reach_mm=np.linalg.norm(tcp[:2, 3] - pair.bases[side][:2, 3]) * 1000,
                    flange_z_base_mm=flange[2, 3] * 1000,
                    tcp_z_mm=tcp_z,
                    mesh_z_mm=mesh_z,
                    guard_z_mm=min(tcp_z, mesh_z),
                    error_mm=mesh_z - h,
                    **info,
                )
            )
            samples.append((row, h))
        if samples:
            fits = compare(floor, side, samples) if len(samples) >= 2 else {}
            report["arms"][name] = dict(records=records, diagnostic_fits=fits)
    if not report["arms"]:
        raise ValueError("No known contact heights")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--urdf", type=Path, default=PIPER_URDF)
    args = parser.parse_args()
    print(json.dumps(audit(args.manifest, args.urdf), indent=2, allow_nan=False))
