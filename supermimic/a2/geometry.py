"""A single metric description of support surfaces for physics, sensors and the learner."""

from dataclasses import dataclass
import math

import numpy as np
import torch

FAMILIES = (
    "flat",
    "ramp_up",
    "ramp_down",
    "bumps",
    "step_up",
    "step_down",
    "boxes",
    "stairs_up",
    "stairs_down",
)
RISES = (0.04, 0.08, 0.11, 0.14, 0.17, 0.20)
TREADS = (0.34, 0.31, 0.28, 0.25, 0.225, 0.20)
WIDTH = 2.2
THICKNESS = 0.025
FOOT_RADIUS = 0.032


@dataclass
class Course:
    family: str
    boxes: np.ndarray  # centre xyz, half-size xyz; local box frame
    box_angles: np.ndarray  # rotation about world Y
    names: tuple
    goal_x: float
    mid_x: float | None
    start_z: float
    end_z: float
    length: float


def make_course(family="flat", level=0, flights=1, seed=0):
    if family not in FAMILIES or level not in range(6) or flights not in (1, 2):
        raise ValueError("Unknown course, difficulty (0..5), or flight count (1 or 2)")
    rng = np.random.default_rng(seed)
    boxes, angles, names = [], [], []

    def slab(name, left, right, top, thickness=THICKNESS, center_y=0.0, width=WIDTH):
        boxes.append(
            (
                (left + right) / 2,
                center_y,
                top - thickness / 2,
                (right - left) / 2,
                width / 2,
                thickness / 2,
            )
        )
        angles.append(0.0)
        names.append(name)

    rising = not family.endswith("down")
    sign = 1 if rising else -1
    rise, tread = RISES[level], TREADS[level]
    start_z = 0.0
    mid = None
    x = 1.0
    if family.startswith("stairs") or family.startswith("step"):
        steps = 6 if family.startswith("stairs") else 1
        count = flights if family.startswith("stairs") else 1
        start_z = 0.0 if rising else steps * count * rise
        slab("approach", -2.0, x, start_z)
        height = start_z
        for run in range(count):
            for step in range(steps):
                height += sign * rise
                slab(f"run{run+1}_step{step+1}", x, x + tread, height)
                x += tread
            if run < count - 1:
                mid = x + 0.5
                slab("middle", x, x + 1.0, height)
                x += 1.0
        end_z = height
    elif family.startswith("ramp"):
        run = 3.0
        height = 0.1 * (level + 1) * 0.5
        start_z = 0.0 if rising else height
        slab("approach", -2.0, x, start_z)
        angle = -math.atan2(sign * height, run)
        boxes.append(
            (
                x + run / 2 - math.sin(angle) * THICKNESS / 2,
                0.0,
                start_z + sign * height / 2 - math.cos(angle) * THICKNESS / 2,
                math.hypot(run, height) / 2,
                WIDTH / 2,
                THICKNESS / 2,
            )
        )
        angles.append(angle)
        names.append("ramp")
        x += run
        end_z = start_z + sign * height
    else:
        x = 4.0
        slab("approach", -2.0, x, 0.0)
        if family == "bumps":
            for i in range(15):
                top = (0.012 + 0.008 * level) * (1 - math.cos(2 * math.pi * i / 5))
                slab(f"bump{i}", 1.0 + 0.2 * i, 1.2 + 0.2 * i, top, max(top, 0.001))
        if family == "boxes":
            for i in range(9):
                for j in range(3):
                    top = rng.uniform(0.01, 0.035 + 0.021 * level)
                    left = 1.0 + i * 0.32
                    slab(
                        f"block{i}_{j}",
                        left,
                        left + 0.25,
                        top,
                        top,
                        (j - 1) * 0.69 + rng.uniform(-0.05, 0.05),
                        rng.uniform(0.45, 0.64),
                    )
        end_z = 0.0
    slab("end", x, x + 2.0, end_z)
    return Course(
        family,
        np.asarray(boxes),
        np.asarray(angles),
        tuple(names),
        x,
        mid,
        start_z,
        end_z,
        x + 2.0,
    )


def _box_offsets(points, boxes, angles):
    delta = points.unsqueeze(-2) - boxes[..., None, :, :3]
    c, s = angles.cos().unsqueeze(-2), angles.sin().unsqueeze(-2)
    x, y, z = delta.unbind(-1)
    return torch.stack((c * x - s * z, y, s * x + c * z), -1)


def geometry_features(points, boxes, box_angles, box_mask=None):
    """At each probe: signed distance to solid, planar edge margin, height above its top."""
    local = _box_offsets(points, boxes, box_angles)
    half = boxes[..., None, :, 3:]
    excess = local.abs() - half
    sdf = excess.clamp_min(0).norm(dim=-1) + excess.amax(-1).clamp_max(0)
    if box_mask is not None:
        sdf = sdf.masked_fill(~box_mask.unsqueeze(-2), float("inf"))
    idx = sdf.argmin(-1, keepdim=True)
    edge = (half[..., :2] - local[..., :2].abs()).amin(-1)
    top = local[..., 2] - half[..., 2]
    return torch.cat(tuple(v.gather(-1, idx) for v in (sdf, edge, top)), -1)


def leg_points(state):
    p, R, _, _, q, _ = state
    hip, thigh, calf = q.reshape(*q.shape[:-1], 4, 3).unbind(-1)
    sign_x = q.new_tensor([1, 1, -1, -1])
    sign_y = q.new_tensor([1, -1, 1, -1])

    def at(fraction):
        dx = -0.275 * (thigh.sin() + fraction * (thigh + calf).sin())
        dz = -0.275 * (thigh.cos() + fraction * (thigh + calf).cos())
        dy = 0.12779 * sign_y
        local = torch.stack(
            (
                0.25944 * sign_x + dx,
                0.075113 * sign_y + hip.cos() * dy - hip.sin() * dz,
                hip.sin() * dy + hip.cos() * dz,
            ),
            -1,
        )
        return p.unsqueeze(-2) + local @ R.transpose(-1, -2)

    return at(1.0), at(0.5)


class CourseBatch:
    def __init__(self, courses, device):
        self.feature_dim = 24
        n = max(len(c.boxes) for c in courses)
        self.boxes = torch.zeros(len(courses), n, 6, device=device)
        self.angles = torch.zeros(len(courses), n, device=device)
        self.mask = torch.zeros(len(courses), n, dtype=torch.bool, device=device)
        for i, c in enumerate(courses):
            k = len(c.boxes)
            self.boxes[i, :k] = torch.as_tensor(c.boxes, device=device)
            self.angles[i, :k] = torch.as_tensor(c.box_angles, device=device)
            self.mask[i, :k] = True

    @staticmethod
    def feet_world(state):
        return leg_points(state)[0]

    def query(self, state, tile_ids):
        boxes, angles, mask = (
            self.boxes[tile_ids],
            self.angles[tile_ids],
            self.mask[tile_ids],
        )
        feet, shanks = leg_points(state)
        probes = torch.cat((feet, shanks), -2)
        features = geometry_features(probes, boxes, angles, mask)
        # Route surface under the body, including the tilted ramp top.
        delta = state[0].unsqueeze(-2) - boxes[..., :3]
        x, y, _ = delta.unbind(-1)
        c, s = angles.cos(), angles.sin()
        half = boxes[..., 3:]
        local_top_x = (x - half[..., 2] * s) / c
        covers = (
            (local_top_x.abs() <= half[..., 0] + 1.0e-6)
            & (y.abs() <= half[..., 1])
            & mask
        )
        top = boxes[..., 2] + (half[..., 2] - s * x) / c
        support = top.masked_fill(~covers, -torch.inf).amax(-1)
        return features.flatten(-2), torch.where(covers.any(-1), support, 0.0)
