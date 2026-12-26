"""Regression checks for A2 scan timing, masked tokens and the exported actor."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from supermimic.a2.export import export_policy
from supermimic.a2.perception import ScanStream, lidar_rays, voxelize_group
from supermimic.a2.policy import A2Policy


def valid_hits(origins, directions):
    return origins + 0.6 * directions, np.ones(len(origins), bool)


class DualLidarTests(unittest.TestCase):
    def test_ray_groups_and_voxel_centroid(self):
        groups = [lidar_rays(i) for i in range(5)]
        for origins, dirs, ids in groups:
            self.assertEqual(tuple(origins.shape), (124, 3))
            torch.testing.assert_close(dirs.norm(dim=-1), torch.ones(124))
            self.assertEqual(ids.bincount().tolist(), [62, 62])
        self.assertEqual(len(torch.cat([g[1][:62] for g in groups]).unique(dim=0)), 310)
        xyz = np.array([[0.401,0.01,-.301], [.403,.015,-.302], [.40,0.0,0.11],
                        [np.nan,0,0], [1.4,0,0]], np.float32)
        pts, valid = voxelize_group(xyz, np.ones(5, bool), np.zeros(5,int), group=0)
        self.assertEqual(valid.sum(), 1)
        np.testing.assert_allclose(pts[0,:3], xyz[:2].mean(axis=0), atol=1e-6)
        self.assertAlmostEqual(pts[0,3], .08)

    def test_delayed_dropped_and_out_of_order_packets(self):
        stream = ScanStream()
        frames = [stream.step(i, valid_hits, delay_ticks=11 if i == 4 else 0,
                              drop_packet=i == 14) for i in range(20)]
        self.assertEqual([f.packet_id for f in frames], [-1]*9 + [1]*10 + [3])
        self.assertEqual(frames[9].published_tick, 9)
        self.assertEqual(frames[9].valid.sum().item(), 350)
        self.assertAlmostEqual(frames[18].age, .18)
        self.assertEqual(frames[18].episode_id, 0)
        self.assertIs(frames[9].points, frames[18].points)
        stream.reset()
        new = stream.step(0, valid_hits)
        self.assertEqual(new.episode_id, 1)
        self.assertFalse(new.valid.any().item())

    def test_invalid_first_return_stays_masked(self):
        stream = ScanStream()
        def occluded(origins, directions):
            # The closest leg return has already been marked unavailable by raycast.
            return origins + directions * .5, np.zeros(len(origins), bool)
        for i in range(5):
            frame = stream.step(i, occluded)
        self.assertEqual(frame.packet_id, 0)
        self.assertFalse(frame.valid.any().item())

    def test_empty_partial_and_exported_policy(self):
        torch.manual_seed(42)
        pi = A2Policy()
        hist = torch.randn(2,10,42)
        cmd = torch.randn(2,3)
        pts = torch.randn(2,350,5)
        valid = torch.zeros(2,350, dtype=torch.bool)
        valid[1, :100] = True
        pts[~valid] = float("nan")
        age = torch.tensor([0., .04])
        inputs = hist, cmd, pts, valid, age
        action, vel, clearance = pi.forward_aux(*inputs)
        self.assertEqual(tuple(action.shape), (2,12))
        self.assertEqual(tuple(vel.shape), (2,3))
        self.assertEqual(tuple(clearance.shape), (2,4))
        self.assertTrue(torch.isfinite(action).all())
        blind = pi(hist, cmd, pts, torch.zeros_like(valid), age)
        self.assertGreater((action[1]-blind[1]).abs().max().item(), 1e-7)
        action.square().sum().backward()
        self.assertGreater(pi.embed.weight.grad.norm().item(), 0.)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "a2_policy.pt"
            export_policy(pi, path)
            recovered = torch.jit.load(str(path))(*inputs)
        torch.testing.assert_close(action.detach(), recovered)


if __name__ == "__main__":
    unittest.main()
