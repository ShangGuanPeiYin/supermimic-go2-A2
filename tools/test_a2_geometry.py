"""Regression checks for physical open treads, model geometry, and route completion."""

import os
from pathlib import Path
import unittest

import numpy as np
import torch

from supermimic.a2.geometry import (
    CourseBatch,
    geometry_features,
    leg_points,
    make_course,
)
from supermimic.go2.mdp import unflatten_state

try:
    import mujoco
    from supermimic.a2.environment import A2Env, DEFAULT_XML

    HAS_ASSET = Path(os.getenv("SUPERMIMIC_A2_XML", DEFAULT_XML)).is_file()
except ImportError:
    HAS_ASSET = False


class GeometryTests(unittest.TestCase):
    def test_two_flights_are_individual_boxes(self):
        for direction, ends in (("stairs_up", (0.0, 2.4)), ("stairs_down", (2.4, 0.0))):
            c = make_course(direction, 5, 2)
            self.assertEqual(len(c.boxes), 15)
            self.assertEqual(c.names[7], "middle")
            np.testing.assert_allclose((c.start_z, c.end_z), ends, atol=1e-8)
            np.testing.assert_allclose(2 * c.boxes[1, 3:], (0.2, 2.2, 0.025))
            np.testing.assert_allclose(c.goal_x, 4.4)
            b = torch.tensor(c.boxes[1:2])[None]
            a = torch.zeros(1, 1)
            xyz = b[:, :, :3].clone().requires_grad_()
            data = geometry_features(xyz, b, a)
            self.assertAlmostEqual(data[0, 0, 0].item(), -0.0125)
            data.sum().backward()
            self.assertTrue(torch.isfinite(xyz.grad).all())


@unittest.skipUnless(HAS_ASSET, "requires the A2 asset and MuJoCo")
class PhysicsTests(unittest.TestCase):
    def test_opening_and_underside(self):
        e = A2Env("stairs_up", level=5, flights=2)

        def physical_ray(xyz, d):
            idx = np.array([-1], np.int32)
            dist = mujoco.mj_ray(
                e.model,
                e.data,
                np.array(xyz),
                np.array(d),
                np.array([1, 0, 0, 0, 0, 0], np.uint8),
                1,
                -1,
                idx,
            )
            return dist, idx[0]

        for z, d, expected in ((0.0, 1.0, 0.175), (0.35, -1.0, 0.15)):
            dist, idx = physical_ray([1.1, 0.0, z], [0.0, 0.0, d])
            self.assertEqual(idx, e.model.geom("course_run1_step1").id)
            self.assertAlmostEqual(dist, expected)
        dist, _ = physical_ray([0.9, 0.0, 0.1], [1.0, 0.0, 0.0])
        self.assertEqual(dist, -1.0)

    def test_reference_matches_differentiable_fk_and_support(self):
        for family in ("stairs_up", "stairs_down", "ramp_up"):
            e = A2Env(family, level=5, flights=2)
            e.reset(yaw=0.09)
            for _ in range(50):
                r = e.step(np.zeros(12))
            self.assertEqual(r["outcome"], "active")
            self.assertTrue(r["contacts"].all())
            state = unflatten_state(torch.tensor(r["state"])[None])
            feet, shanks = leg_points(state)
            np.testing.assert_allclose(feet[0], r["feet"], atol=1e-5)
            np.testing.assert_allclose(shanks[0], r["shanks"], atol=1e-5)
            _, z = CourseBatch([e.geometry], "cpu").query(state, torch.tensor([0]))
            self.assertAlmostEqual(z.item(), e.geometry.start_z, places=5)

    def test_final_support_requires_order_contact_and_stationary_hold(self):
        e = A2Env("stairs_down", level=5, flights=2)
        r = e.observe()
        r["state"][0] = e.geometry.goal_x + 0.3
        r["feet"][:, 0] = e.geometry.goal_x + 0.25
        r["terminal_feet"][:] = True
        for _ in range(55):
            e._advance_route(r)
        self.assertEqual(e.outcome, "active")
        e.mid_passed = True
        r["feet"][2, 0] = e.geometry.goal_x - 0.05
        for _ in range(55):
            e._advance_route(r)
        self.assertFalse(e.stopping)
        r["feet"][2, 0] += 0.1
        for _ in range(49):
            e._advance_route(r)
        self.assertEqual(e.outcome, "active")
        np.testing.assert_array_equal(e.command, np.zeros(3))
        r["terminal_feet"][0] = False
        e._advance_route(r)
        self.assertEqual(e.stationary, 0)
        r["terminal_feet"][:] = True
        for _ in range(50):
            e._advance_route(r)
        self.assertEqual(e.outcome, "passed")

    def test_crouch_and_brief_shank_contact(self):
        env = A2Env()
        r = env.observe()
        r["base_clearance"] = 0.15
        env._advance_route(r)
        self.assertEqual((env.outcome, r["failure_reason"]), ("fall", "base_too_low"))
        r = env.reset()
        r["shank_support"] = 0.15
        for _ in range(5):
            env._advance_route(r)
        self.assertEqual(env.outcome, "active")
        r["shank_support"] = 0.0
        env._advance_route(r)
        self.assertEqual(env.shank_steps, 0)
        r["shank_support"] = 0.15
        for _ in range(6):
            env._advance_route(r)
        self.assertEqual(
            (env.outcome, r["failure_reason"]), ("fall", "sustained_shank_support")
        )

    def test_support_reference_tracks_loaded_treads(self):
        e = A2Env("stairs_up", 5, 2)
        # As the base crosses the leading edge, rear support remains on the lower tread.
        p = np.array([1.03, 0.0, 0.36])
        feet = np.array(
            [
                [1.12, 0.17, 0.232],
                [1.12, -0.17, 0.232],
                [0.8, 0.17, 0.032],
                [0.8, -0.17, 0.032],
            ]
        )
        contacts = np.array([False, False, True, True])
        self.assertAlmostEqual(e._support_at_body(p, feet, contacts), 0.0)
        self.assertAlmostEqual(e._support_at_body(p, feet, ~contacts), 0.20)
        # Occluded/empty gap during swing retains the last support height.
        e.support_height = 0.2
        self.assertAlmostEqual(e._support_at_body(p, feet, np.zeros(4, bool)), 0.20)
        # On a ramp, interpolate the inclined top under the base between loaded feet.
        e = A2Env("ramp_up", 5)
        feet[:, 0] = [2.4, 2.4, 1.6, 1.6]
        feet[:, 2] = 0.1 * (feet[:, 0] - 1) + 0.032
        self.assertAlmostEqual(
            e._support_at_body(np.array([2.0, 0.0, 0.44]), feet, np.ones(4, bool)), 0.1
        )

    def test_body_can_occlude_incoming_rays(self):
        e = A2Env()
        _, valid = e.raycast(
            np.array([[0.9, 0.0, 0.1], [0.8, 0.6, 0.4]]),
            np.array([[-1.0, 0.0, -0.15], [0.0, 0.0, -1.0]]),
        )
        np.testing.assert_array_equal(valid, [False, True])


if __name__ == "__main__":
    unittest.main()
