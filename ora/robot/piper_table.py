"""End-effector mesh clearance against the calibrated table plane, in metres."""

import numpy as np


class TableContact(RuntimeError):
    pass


class PiperTable:
    def __init__(self, pair, cfg, *, both=True):
        import mujoco

        self.mj = mujoco
        self.both = both
        self.pair = pair
        self.model = mujoco.MjModel.from_xml_path(str(cfg["urdf"]))
        self.data = mujoco.MjData(self.model)
        self.meshes = []
        for geom in range(self.model.ngeom):
            name = self.model.body(self.model.geom(geom).bodyid[0]).name
            if name not in tuple(
                f"{side}_{part}"
                for side in (("left", "right") if self.both else ("left",))
                for part in ("gripper_base", "link7", "link8")
            ):
                continue
            mesh = self.model.geom_dataid[geom]
            if mesh < 0:
                raise RuntimeError("Expected gripper mesh")
            start = self.model.mesh_vertadr[mesh]
            count = self.model.mesh_vertnum[mesh]
            self.meshes.append((geom, self.model.mesh_vert[start : start + count].copy()))
        if not self.meshes:
            raise RuntimeError("No end effector geometry")
        self.height = pair.table_to_ora[2, 3]

    def clearance(self, q):
        for i, side in enumerate(("left", "right")):
            for j, value in enumerate(q[i, :6]):
                self.data.joint(f"{side}_joint{j + 1}").qpos[:] = value
            self.data.joint(f"{side}_joint7").qpos[:] = q[i, 6] / 2
            self.data.joint(f"{side}_joint8").qpos[:] = -q[i, 6] / 2
        self.mj.mj_forward(self.model, self.data)
        if self.both:
            for contact in self.data.contact:
                names = [self.model.body(self.model.geom(g).bodyid[0]).name for g in contact.geom]
                if contact.dist < 0 and {name.split("_")[0] for name in names} == {"left", "right"}:
                    raise TableContact(f"Inter-arm collision: {names}")
        return min(
            float((verts @ self.data.geom_xmat[g].reshape(3, 3).T + self.data.geom_xpos[g])[:, 2].min() - self.height)
            for g, verts in self.meshes
        )

    def check(self, q):
        clearance = self.clearance(q)
        if clearance <= 0:
            raise TableContact(f"End effector intersects table: {clearance * 1000:.2f} mm")
        return clearance

    def check_path(self, measured, rows):
        """Check interpolated knots and the player's final underflow interval."""
        start = np.array(measured, float, copy=True).reshape(2, 7)
        start[:, 6] = np.clip(1 - start[:, 6] / self.pair.width, 0, 1)
        rows = np.asarray(rows).reshape(-1, 2, 7)
        end = 2 * rows[-1] - rows[-2]
        end[:, :6] = np.clip(end[:, :6], self.pair.lo, self.pair.hi)
        end[:, 6] = np.clip(end[:, 6], 0, 1)
        knots = np.concatenate([start[None], rows, end[None]])
        minimum = float("inf")
        for a, b in zip(knots[:-1], knots[1:], strict=True):
            for fraction in np.linspace(0, 1, 31):
                q = (1 - fraction) * a + fraction * b
                q[:, 6] = self.pair.width * (1 - q[:, 6])
                minimum = min(minimum, self.check(q))
        return minimum


class PiperFloor:
    """Independent per-arm guard for direct playback. All openings here are metres."""

    margin = 0.005

    def __init__(self, pair, cfg):
        from scipy.spatial import ConvexHull

        table = PiperTable(pair, cfg, both=True)
        self.pair = pair
        self.height = float(table.height)
        # Scratch data owned by the playback thread. project() only reads the hulls.
        self._mj, self._model, self._data = table.mj, table.model, table.data
        self._arm = []
        for name in ("left", "right"):
            joints = [table.model.joint(f"{name}_joint{i}") for i in range(1, 7)]
            self._arm.append(
                (
                    [int(j.qposadr[0]) for j in joints],
                    [int(j.dofadr[0]) for j in joints],
                    table.model.body(f"{name}_calibrated_tcp").id,
                )
            )
        self.parts = [[], []]
        # In the TCP frame each finger translates linearly with the opening.
        # Cache hull vertices once. The minimum of a linear projection is on the hull.
        q = np.zeros((2, 7))

        def vertices(width):
            q[:, 6] = width
            table.clearance(q)
            return [v @ table.data.geom_xmat[g].reshape(3, 3).T + table.data.geom_xpos[g] for g, v in table.meshes]

        closed, opened = vertices(0), vertices(pair.width)
        for side, name in enumerate(("left", "right")):
            tcp = pair.fk(side, np.zeros(6))
            found = set()
            for (geom, _), a, b in zip(table.meshes, closed, opened, strict=True):
                body = table.model.body(table.model.geom_bodyid[geom]).name
                if not body.startswith(name + "_"):
                    continue
                found.add(body)
                local = (a - tcp[:3, 3]) @ tcp[:3, :3]
                axis = (b[0] - a[0]) @ tcp[:3, :3] / pair.width
                self.parts[side].append((local[ConvexHull(local).vertices], axis))
            if found != {f"{name}_{part}" for part in ("gripper_base", "link7", "link8")}:
                raise ValueError(f"Incomplete {name} end-effector geometry")

    def _planes(self, side, z, height):
        """Clearances in metres as intercept + slope * jaw width, including the TCP."""
        base = height - self.height
        return [(base, 0.0)] + [(base + (vertices @ z).min(), axis @ z) for vertices, axis in self.parts[side]]

    def _at(self, side, joints):
        qi, _, body = self._arm[side]
        self._data.qpos[qi] = joints
        self._mj.mj_kinematics(self._model, self._data)
        return self._planes(side, self._data.xmat[body, 6:], self._data.xpos[body, 2])

    @staticmethod
    def _low(planes, width):
        return min(b + slope * width for b, slope in planes)

    def clearance(self, side, row):
        return float(self._low(self._at(side, row[:6]), row[6]))

    def check(self, q):
        # Home preparation has no policy to replan it.
        for side, row in enumerate(q):
            if self.clearance(side, row) < self.margin:
                raise TableContact("Home path violates the 5 mm end-effector floor")

    def project(self, actions, state):
        """Project each measured-anchor Cartesian goal vertically BEFORE solving IK."""
        from ora.robot.controllers import VirtualLeaderEefController

        rotation = VirtualLeaderEefController._rot6d_to_matrix
        result = np.array(actions, dtype=float, copy=True)
        for side, anchor in enumerate(np.asarray(state).reshape(2, 10)):
            base = rotation(anchor[3:9], "anchor_state")
            width = self.pair.width * (1 - anchor[9])
            for action in result[:, side * 10 : (side + 1) * 10]:
                z = rotation(action[3:9], "action")[2] @ base
                planes = self._planes(side, z, anchor[2] + action[2])
                # A request to open wider must not change the arm target.
                action[2] += max(0.0, self.margin - self._low(planes, width))
        return result

    @staticmethod
    def joint_command(joints):
        # pyAgxArm sends integer millidegrees. Check the actual quantized goal.
        return np.deg2rad(np.rint(np.rad2deg(joints) * 1000) / 1000)

    def _lift(self, side, goal, widths, starts):
        """Correct only the vertical deficit, including dips along joint interpolation."""
        q = goal.copy()
        qi, vi, body = self._arm[side]
        mj, model, data = self._mj, self._model, self._data
        target = self.pair.fk(side, goal)
        jac = np.empty((6, model.nv))
        for _ in range(4):
            tcp = self.pair.fk(side, q)
            planes = self._planes(side, tcp[2, :3], tcp[2, 3])
            deficit = self.margin - min(self._low(planes, w) for w in widths)
            for start in starts:
                delta = q - start
                steps = int(np.ceil(np.abs(delta).sum() / 0.02))
                if steps <= 1:
                    continue
                # A lift at the endpoint contributes approximately t times as
                # much height at fraction t. Recheck the quantized path below.
                first = self._at(side, start)
                initial = min(self._low(first, w) for w in widths)
                prev = initial
                for i in range(1, steps):
                    t = i / steps
                    planes = self._at(side, start + t * delta)
                    low = min(self._low(planes, w) for w in widths)
                    required = min(self.margin, initial + t * (self.margin - initial))
                    # Reserve rounding clearance at interior samples. A simultaneous
                    # jaw opening can consume the small gap at the start of a slide.
                    if i == 1 and initial < self.margin + 0.00005:
                        required = max(required, initial)
                    deficit = max(deficit, (required + 0.000015 - low) / t)
                    if initial < self.margin and prev < self.margin:
                        deficit = max(deficit, (prev + 0.00002 - low) * steps)
                    prev = low
            if deficit <= 0:
                break
            data.qpos[qi] = q
            mj.mj_kinematics(model, data)
            mj.mj_comPos(model, data)
            mj.mj_jac(model, data, jac[:3], jac[3:], tcp[:3, 3].copy(), body)
            error = np.zeros(6)
            error[:2] = target[:2, 3] - tcp[:2, 3]
            error[2] = deficit + 0.00025
            # Prioritize translation at wrist limits. Resolve with saturated
            # joints fixed instead of clipping away the vertical correction.
            J = jac[:, vi]
            J[3:] *= 0.04
            lo, hi = self.pair.lo[side] - q, self.pair.hi[side] - q
            free = np.ones(6, dtype=bool)
            step = np.zeros(6)
            for _ in range(6):
                step[free] = np.linalg.lstsq(J[:, free], error - J[:, ~free] @ step[~free], rcond=0.005)[0]
                excess = step - np.clip(step, lo, hi)
                k = np.argmax(abs(excess))
                if excess[k] == 0:
                    break
                step[k] -= excess[k]
                free[k] = False
            q = self.joint_command(q + step)
            if np.max(abs(q - goal)) > 0.15:
                return goal
        return q

    def _path(self, side, start, end, widths, clip):
        """Return the first safe prefix and jaw constraints along that prefix."""
        delta = end - start
        steps = max(1, int(np.ceil(np.abs(delta).sum() / 0.04)))

        def evaluate(t):
            q = start + delta * t
            if t > 0:
                q = self.joint_command(q)
            planes = self._at(side, q)
            return min(self._low(planes, w) for w in widths), planes

        initial, first = evaluate(0)
        path = [first]
        lo = 0.0
        for i in range(1, steps + 1):
            hi = i / steps
            low, planes = evaluate(hi)
            if low < self.margin:
                # If feedback is already too low, allow only a retreat out of the violation.
                if initial < self.margin:
                    if low < initial or i == steps:
                        return None, [first]
                    initial = low
                else:
                    if not clip:
                        return None, [first]
                    for _ in range(14):
                        mid = (lo + hi) / 2
                        height, candidate = evaluate(mid)
                        if height >= self.margin:
                            lo, planes = mid, candidate
                        else:
                            hi = mid
                    if lo == 0:
                        return None, [first]
                    path.append(planes)
                    return self.joint_command(start + delta * lo), path
            else:
                initial = self.margin
            lo = hi
            path.append(planes)
        return end, path

    def limit(self, side, measured, last, goal):
        """Return independent joint and width commands. None holds that channel."""
        goal = goal.copy()
        goal[:6] = self.joint_command(goal[:6])
        goal[6] = round(goal[6] * 1e6) / 1e6
        widths = (measured[6],) if last is None else (measured[6], last[6])
        # A scalar prefix of a diagonal move can erase all horizontal motion.
        # Correct the vertical component before testing either in-flight path.
        target = goal[:6]
        if not np.array_equal(target, self.joint_command(measured[:6])):
            starts = [measured[:6]]
            if last is not None and not np.array_equal(last[:6], measured[:6]):
                starts.append(last[:6])
            target = self._lift(side, target, widths, starts)
        joints, path = self._path(side, measured[:6], target, widths, True)
        # The last setpoint may still be in flight. Do not assume synchronized drives.
        if last is not None:
            if joints is not None:
                joints, previous = self._path(side, last[:6], joints, widths, False)
            if joints is None:
                _, path = self._path(side, measured[:6], last[:6], widths, False)
                path.append(self._at(side, last[:6]))
            else:
                path.extend(previous)
        # At a fixed pose each finger translates linearly. Intersect all safe
        # width intervals, then move only towards the requested opening.
        lower, upper = sorted((measured[6], goal[6]))
        low_at_start = self._low(path[0], measured[6])
        for planes in path:
            # Closing can proceed while recovering from feedback below the margin
            # provided neither fingertip lowers the current minimum clearance.
            minimum = self.margin
            if goal[6] < measured[6]:
                minimum = min(minimum, *(self._low(planes, w) for w in widths))
            elif goal[6] > measured[6] and self._low(planes, measured[6]) < low_at_start:
                # Leave interpolation clearance when widening a tilted gripper.
                minimum = min(self.margin + 0.00002, self._low(planes, measured[6]))
            for b, slope in planes:
                if abs(slope) < 1e-12:
                    if b < minimum:
                        return joints, None
                elif slope > 0:
                    lower = max(lower, (minimum - b) / slope)
                else:
                    upper = min(upper, (minimum - b) / slope)
        # Round inward to the SDK's integer micrometres.
        lo = np.ceil(lower * 1e6 - 1e-9)
        hi = np.floor(upper * 1e6 + 1e-9)
        if lo > hi:
            return joints, None
        return joints, float(min(hi, max(lo, round(goal[6] * 1e6))) / 1e6)
