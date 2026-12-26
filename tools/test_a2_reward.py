"""Command-v3 tracking, reward accounting, sampling, and terminal target regressions."""

import random
import unittest
from collections import Counter

import torch

from supermimic.a2 import commands, reward
from supermimic.a2.geometry import CourseBatch, make_course
from supermimic.a2.learner import physical_return
from supermimic.go2.mdp import VelocityMDP


class RewardTests(unittest.TestCase):
    def test_signed_command_ranking_for_all_axes_at_both_signs(self):
        for axis in range(3):
            for signed in (-0.4, 0.4):
                c = torch.zeros(4, 3)
                c[:, axis] = signed
                v = c.clone()
                v[1] *= 0.5
                v[2].zero_()
                v[3] *= -1.0
                parts, standing = reward.command_terms(v, c)
                self.assertFalse(standing.any())
                torch.testing.assert_close(
                    sum(parts.values()), torch.tensor([3.0, 2.25, 0.0, -3.0])
                )

    def test_pure_drift_and_mixed_active_channel_average(self):
        c = torch.tensor(
            [[0.4, 0.0, 0.0], [0.0, 0.0, 0.6], [0.4, 0.0, 0.6], [0.0, 0.0, 0.0]]
        )
        v = torch.tensor(
            [[0.4, 0.0, 0.5], [0.3, 0.4, 0.6], [0.4, 0.0, 0.0], [0.0, 0.0, 0.0]]
        )
        parts, stand = reward.command_terms(v, c)
        torch.testing.assert_close(
            sum(parts.values()), torch.tensor([2.9375, 2.875, 1.5, 0.0])
        )
        self.assertEqual(stand.tolist(), [False, False, False, True])

    def test_dt_failure_once_and_no_flat_edge_charge(self):
        n = 3
        q = torch.tensor([-0.1, 0.9, -1.8] * 4)
        mdp = VelocityMDP(q, q - 2, q + 2)
        pose = q.expand(n, -1)
        state = (
            torch.tensor([[0.0, 0.0, reward.CFG.stand_height]]).expand(n, -1),
            torch.eye(3).expand(n, -1, -1),
            torch.zeros(n, 3),
            torch.zeros(n, 3),
            pose,
            torch.zeros_like(pose),
        )
        flat = CourseBatch([make_course()], "cpu")
        g, s = flat.query(state, torch.zeros(n, dtype=torch.long))
        g[:, torch.tensor([1, 4, 7, 10])] = -0.03
        parts = reward.terms(
            mdp,
            state,
            state,
            torch.zeros(n, 3),
            torch.ones(n, 12),
            torch.ones(n, 12),
            g,
            s,
            torch.tensor([[1.0] * 4, [1.0] * 4, [0.0] * 4]),
            torch.tensor([0.0, 1.0, 0.2]),
            edge_relevant=torch.tensor([False, True, False]),
        )
        torch.testing.assert_close(parts["failure"], torch.tensor([0.0, -1.0, -0.2]))
        torch.testing.assert_close(parts["stand"], torch.tensor([0.06, 0.06, 0.0]))
        self.assertEqual(float(parts["foot_edge"][0]), 0.0)
        self.assertLess(float(parts["foot_edge"][1]), 0.0)
        twice = reward.terms(
            mdp,
            state,
            state,
            torch.zeros(n, 3),
            torch.ones(n, 12),
            torch.ones(n, 12),
            g,
            s,
            torch.ones(n, 4),
            torch.zeros(n),
            edge_relevant=torch.zeros(n, dtype=torch.bool),
        )
        torch.testing.assert_close(
            twice["action_magnitude"], torch.full((n,), -0.35 * 0.02)
        )

    def test_sampler_proportions_signs_and_minimum_magnitudes(self):
        r = random.Random(41)
        counts = Counter()
        for _ in range(10000):
            cmd = commands.draw(r)
            live = [(i, v) for i, v in enumerate(cmd) if v]
            if len(live) == 1:
                i, v = live[0]
                counts[(i, v > 0)] += 1
            counts[len(live)] += 1
            for i, v in live:
                self.assertGreater(abs(v), 0.15 if i == 2 else 0.1)
        self.assertAlmostEqual(counts[0] / 10000, 0.15, delta=0.02)
        self.assertAlmostEqual(counts[1] / 10000, 0.6, delta=0.02)
        self.assertAlmostEqual(counts[3] / 10000, 0.25, delta=0.02)
        for i in range(3):
            for sign in (True, False):
                self.assertAlmostEqual(counts[i, sign] / 10000, 0.1, delta=0.02)

    def test_bootstrap_only_nonterminal_or_pure_timeout(self):
        # All entries start with reward 1. A branch spans 1, 2 or 3 actual steps.
        target = physical_return(
            torch.tensor(
                [[1.0, 0.0, 0.0], [1.0, 2.0, 0.0], [1.0, 2.0, 3.0], [1.0, 2.0, 0.0]]
            ),
            torch.tensor([1, 2, 3, 2]),
            torch.tensor([False, True, True, True]),
            torch.tensor([False, False, False, True]),
            torch.full((4,), 2.0),
            gamma=0.5,
        )
        torch.testing.assert_close(target, torch.tensor([2.0, 2.0, 2.75, 2.5]))


if __name__ == "__main__":
    unittest.main()
