"""Non-contact approach checks for a calibrated, supervised two-object tabletop."""

import json
import time

import numpy as np

from ora.robot.piper import read_rgbd


class TableScene:
    def __init__(self, pair, cfg, reference):
        import cv2

        h = json.loads((cfg["urdf"].parent / "head_to_table.json").read_text())
        meta, image, depth = read_rgbd(cfg["serials"][0])
        rgb = np.asarray(image)
        if np.mean(np.max(abs(rgb.astype(float) - np.asarray(reference)), axis=2) > 35) > 0.01:
            raise RuntimeError("Scene changed during inference")
        k = np.array(meta["K"])
        c = pair.table_to_ora @ np.array(h["T_world_from_camera"])
        self.floor = pair.table_to_ora[2, 3]
        depth_m = depth * meta["depth_units_m"] * h["migration_delta"]["depth_scale_correction"]
        v, u = np.indices(depth.shape)
        cloud = (
            np.stack(((u - k[0, 2]) / k[0, 0] * depth_m, (v - k[1, 2]) / k[1, 1] * depth_m, depth_m), axis=-1)
            @ c[:3, :3].T
            + c[:3, 3]
        )
        measured = (depth_m > 0.1) & (depth_m < 1.5)
        table = measured & (abs(cloud[:, :, 1]) < 0.3) & (cloud[:, :, 0] > 0.38) & (cloud[:, :, 0] < 0.78)
        if table.sum() < 20000 or abs(np.median(cloud[table, 2]) - self.floor) > 0.012:
            raise RuntimeError("Table depth inconsistent with calibration")
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        hue, sat, val = hsv.transpose(2, 0, 1)
        self.objects = []
        for mask, radius, height in [((hue >= 12) & (hue <= 39), 0.03, 0.04), ((hue > 165) | (hue < 8), 0.05, 0.11)]:
            candidates = (
                table
                & mask
                & (sat > 90)
                & (val > 70)
                & (cloud[:, :, 2] > self.floor - 0.015)
                & (cloud[:, :, 2] < self.floor + height + 0.01)
            )
            count, labels, stats, _ = cv2.connectedComponentsWithStats(candidates.astype("uint8"))
            found = [cloud[labels == j] for j in range(1, count) if stats[j, -1] > 100]
            if len(found) != 1:
                raise RuntimeError("Ambiguous tabletop object")
            self.objects.append((np.median(found[0][:, :2], axis=0), radius, self.floor + height))
        self.stamp = meta["captured_monotonic"]
        if not 0 <= time.monotonic() - self.stamp < 0.25:
            raise RuntimeError("Stale scene")

    def check(self, tcp):
        # Inflate both fingers at maximum opening, including TCP offset and tracking uncertainty.
        center = tcp[:3, 3]
        r = tcp[:3, :3]
        tips = center + np.array([[0, -0.05, 0], [0, 0.05, 0]]) @ r.T
        if center[2] - self.floor < 0.1 or tips[:, 2].min() - self.floor < 0.08 or r[2, 2] > 0.05:
            raise ValueError("Outside calibrated hover corridor")
        for xy, radius, top in self.objects:
            if np.linalg.norm(center[:2] - xy) < radius + 0.085 and tips[:, 2].min() - top < 0.05:
                raise ValueError("Insufficient clearance above tabletop object")
