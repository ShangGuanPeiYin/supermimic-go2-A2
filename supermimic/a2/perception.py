"""Body-frame dual-LiDAR observations for the A2 50 Hz controller."""

from dataclasses import dataclass
from functools import lru_cache
import hashlib

import numpy as np
import torch


CONTROL_DT = 0.02
GROUP_COUNT = 5
POINTS_PER_GROUP = 70
POINT_COUNT = GROUP_COUNT * POINTS_PER_GROUP
POINT_CHANNELS = 5  # xyz in acquisition body frame, seconds before scan end, sensor id
ORIGINS = ((0.32, 0.0, 0.11), (-0.32, 0.0, 0.11))
ROI_MIN = (-1.2, -0.6, -1.0)
ROI_MAX = (1.2, 0.6, 0.5)


@lru_cache(maxsize=1)
def _ray_pattern():
    azimuth = np.deg2rad(np.linspace(-140.0, 140.0, 31))
    elevation = np.deg2rad(np.linspace(-84.0, -18.0, 10))
    az, el = np.meshgrid(azimuth, elevation, indexing="ij")
    front = np.stack((np.cos(az) * np.cos(el), np.sin(az) * np.cos(el), np.sin(el)), -1)
    front = front.reshape(-1, 3)
    groups = np.random.default_rng(1701).permutation(len(front)).reshape(GROUP_COUNT, -1)
    pattern = []
    for group in groups:
        directions = np.concatenate((front[group], front[group] * [-1.0, -1.0, 1.0]))
        ids = np.repeat(np.arange(2), len(group))
        pattern.append((np.asarray(ORIGINS, np.float32)[ids], directions.astype(np.float32), ids))
    return pattern


def observation_signature(voxel_size=0.04):
    """Serializable contract for cross-platform replay, export and evaluation."""
    digest = hashlib.sha256()
    for origins, directions, ids in _ray_pattern():
        for array, dtype in ((origins, "<f4"), (directions, "<f4"), (ids, "<i8")):
            digest.update(array.astype(dtype, copy=False).tobytes(order="C"))
    return dict(version="a2-dual-lidar-v1", ray_pattern_sha256=digest.hexdigest(),
                roi_min=list(ROI_MIN), roi_max=list(ROI_MAX), voxel_size=float(voxel_size),
                point_shape=[POINT_COUNT, POINT_CHANNELS], points_per_group=POINTS_PER_GROUP,
                group_count=GROUP_COUNT, control_period_s=CONTROL_DT, publish_phase=GROUP_COUNT-1,
                channels=["body_x", "body_y", "body_z", "age_at_scan_end_s", "sensor_id"],
                history_shape=[10, 42], history_fields=["q_minus_default", "qd", "body_omega",
                                                         "projected_gravity", "previous_action"])


def lidar_rays(group, device="cpu", dtype=torch.float32):
    """Return sensor origins, unit directions and sensor ids for one 20 ms group."""
    if not 0 <= group < GROUP_COUNT:
        raise ValueError("group must be in [0, 4]")
    origins, directions, ids = _ray_pattern()[group]
    return (
        torch.as_tensor(origins, device=device, dtype=dtype),
        torch.as_tensor(directions, device=device, dtype=dtype),
        torch.as_tensor(ids, device=device, dtype=torch.long),
    )


def voxelize_group(hits, valid, sensor_ids, group, voxel_size=0.04):
    """Reduce a group to 70 slots. Voxel averaging is independent for each LiDAR."""
    if voxel_size <= 0 or not 0 <= group < GROUP_COUNT:
        raise ValueError("invalid voxel size or LiDAR group")
    hits = np.asarray(hits, dtype=np.float32)
    valid = np.asarray(valid, dtype=bool)
    sensor_ids = np.asarray(sensor_ids, dtype=np.int64)
    if hits.ndim != 2 or hits.shape[1] != 3 or hits.shape[:1] != sensor_ids.shape or valid.shape != sensor_ids.shape:
        raise ValueError("expected hits [rays,3], valid [rays], sensor_ids [rays]")
    if np.any((sensor_ids < 0) | (sensor_ids > 1)):
        raise ValueError("sensor id must be 0 or 1")
    lower = np.asarray(ROI_MIN, dtype=np.float32)
    upper = np.asarray(ROI_MAX, dtype=np.float32)
    in_roi = ((hits >= lower) & (hits < upper)).all(axis=1)
    valid = valid & np.isfinite(hits).all(axis=1) & in_roi
    valid &= np.sum((hits - np.asarray(ORIGINS, dtype=np.float32)[sensor_ids]) ** 2, axis=1) >= 0.15 ** 2
    xyz, sources = hits[valid], sensor_ids[valid]
    out = np.zeros((POINTS_PER_GROUP, POINT_CHANNELS), np.float32)
    mask = np.zeros(POINTS_PER_GROUP, bool)
    if not len(xyz):
        return out, mask

    indices = np.floor((xyz - lower) / voxel_size).astype(np.int64)
    keys, inverse, counts = np.unique(
        np.column_stack((sources, indices)), axis=0, return_inverse=True, return_counts=True
    )
    means = np.zeros((len(keys), 3), dtype=np.float64)
    np.add.at(means, inverse.reshape(-1), xyz)
    means /= counts[:, None]

    # Equal quotas protect the rear field; unused capacity goes to the other sensor.
    counts_by_sensor = np.bincount(keys[:, 0], minlength=2)
    quotas = np.minimum(counts_by_sensor, POINTS_PER_GROUP // 2)
    extra_sensor = int(np.argmax(counts_by_sensor - quotas))
    quotas[extra_sensor] += min(POINTS_PER_GROUP - quotas.sum(), counts_by_sensor[extra_sensor] - quotas[extra_sensor])
    start = 0
    for sensor, quota in enumerate(quotas):
        if quota == 0:
            continue
        candidates = np.flatnonzero(keys[:, 0] == sensor)
        # Sorted XYZ voxel keys and evenly spaced ranks give a deterministic spread.
        selected = candidates[((np.arange(quota) + 0.5) * len(candidates) / quota).astype(int)]
        end = start + quota
        out[start:end, :3] = means[selected]
        out[start:end, 3] = (GROUP_COUNT - 1 - group) * CONTROL_DT
        out[start:end, 4] = sensor
        mask[start:end] = True
        start = end
    return out, mask


@dataclass(frozen=True)
class ScanFrame:
    points: torch.Tensor
    valid: torch.Tensor
    episode_id: int
    packet_id: int
    published_tick: int
    age: float  # seconds since newest group's acquisition, including publication latency
    nominal_remaining_steps: int


class ScanStream:
    """One A2 sensor stream. Call once before selecting each action, starting at tick 0."""

    def __init__(self, device="cpu", voxel_size=0.04):
        self.device = device
        self.voxel_size = voxel_size
        self.episode_id = -1
        self.reset()

    def reset(self):
        self.episode_id += 1
        self.next_tick = 0
        self._groups = []
        self._pending = []
        self._active = None
        self._empty_points = torch.zeros((POINT_COUNT, POINT_CHANNELS), device=self.device)
        self._empty_mask = torch.zeros(POINT_COUNT, dtype=torch.bool, device=self.device)

    def step(self, tick, raycast, delay_ticks=0, drop_packet=False):
        """raycast(origins, directions) returns body-frame XYZ and first-terrain-hit mask.

        delay_ticks and drop_packet are sampled by the caller at scan completion.
        A delayed packet older than the currently visible one is never reactivated.
        """
        if tick != self.next_tick or delay_ticks < 0 or int(delay_ticks) != delay_ticks:
            raise ValueError("use consecutive episode ticks and nonnegative integral delay")
        group = tick % GROUP_COUNT
        origins, directions, sensor_ids = _ray_pattern()[group]
        hits, hit_mask = raycast(origins, directions)
        points, valid = voxelize_group(hits, hit_mask, sensor_ids, group, self.voxel_size)
        self._groups.append((points, valid))
        if group == GROUP_COUNT - 1:
            if not drop_packet:
                packet, mask = (np.concatenate(items) for items in zip(*self._groups))
                self._pending.append((
                    tick + int(delay_ticks), tick,
                    torch.as_tensor(packet, device=self.device), torch.as_tensor(mask, device=self.device),
                ))
            self._groups.clear()

        ready = [item for item in self._pending if item[0] <= tick]
        if ready:
            newest = max(ready, key=lambda item: item[1])
            if self._active is None or self._active[1] < newest[1]:
                self._active = newest
            self._pending = [item for item in self._pending if item[0] > tick]
        self.next_tick += 1
        steps = (GROUP_COUNT - 1 - group) or GROUP_COUNT
        if self._active is None:
            return ScanFrame(self._empty_points, self._empty_mask, self.episode_id, -1, -1, 0.0, steps)
        published, acquired, points, valid = self._active
        return ScanFrame(points, valid, self.episode_id, acquired // GROUP_COUNT, published, (tick - acquired) * CONTROL_DT, steps)
