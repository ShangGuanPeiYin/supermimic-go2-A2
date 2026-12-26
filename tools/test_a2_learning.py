"""A2 scan boundary, stage progression and return regressions; CPU only."""

import unittest

import torch

from supermimic.a2.curriculum import Curriculum
from supermimic.a2.learner import scan_returns
from supermimic.a2.perception import ScanFrame
from supermimic.a2.replay import A2Replay


class ScanReplayTest(unittest.TestCase):
    def setUp(self):
        self.replay = A2Replay(9, 1, "cpu")

    def add(self, episode, tick, packet):
        r = self.replay
        t = {key: torch.zeros_like(v[0]) for key, v in r.data.items()}
        for key, value in (
            ("episode_id", episode),
            ("packet_id", packet),
            ("ep_step", tick),
        ):
            t[key].fill_(value)
        t["obs"].fill_(10 * episode + tick)
        frame = ScanFrame(
            torch.full((350, 5), float(episode * 10 + packet)),
            torch.full((350,), packet >= 0),
            episode,
            packet,
            tick,
            0.0,
            1,
        )
        r.add(t, [frame])

    def test_wrap_reset_and_future_packet(self):
        for tick, p in enumerate([-1, -1, 0, 0, 0, 0, 0, 1, 1]):
            self.add(0, tick, p)
        for tick, p in enumerate([-1, -1]):
            self.add(1, tick, p)
        sample = self.replay.starts(
            torch.tensor([0, 2, 4, 5, 6, 7]), torch.tensor([0] * 6)
        )
        self.assertEqual(sample["horizon"].tolist(), [5, 3, 1, 2, 1, 2])
        self.assertEqual(sample["history"][-1, :, 0].tolist(), [10.0] * 10)
        self.assertEqual(
            sample["points"][:, 0, 0].tolist(), [0.0, 0.0, 0.0, 1.0, 1.0, 9.0]
        )
        self.assertFalse(sample["valid"][-1].any())
        self.assertEqual(len(self.replay.packets), 3)
        for tick in range(2, 12):
            self.add(1, tick, 4)
        self.assertEqual(list(self.replay.packets), [(0, 1, 4)])

    def test_physical_value_window_stops_at_reset_timeout_and_replay_tail(self):
        for tick in range(6):
            self.add(0, tick, 0)
        for tick in range(4):
            self.add(1, tick, 0)
        # The oldest row (tick zero) has wrapped. At age four, ep0 times out.
        r = self.replay
        age = torch.arange(r.size)
        rows = r._row(age)
        r.data["r"][rows, 0] = age.float() + 1
        r.data["done"][rows[4], 0] = True
        r.data["timeout"][rows[4], 0] = True
        r.data["done"][rows[6], 0] = True
        start, end, rewards, length = r.value_windows(
            torch.tensor([0, 4, 5, 8]), torch.zeros(4, dtype=torch.long), 32
        )
        self.assertEqual(length.tolist(), [5, 1, 2, 1])
        self.assertEqual(end["timeout"].tolist(), [True, True, False, False])
        self.assertEqual(end["done"].tolist(), [True, True, True, False])
        self.assertEqual(rewards.sum(1).tolist(), [15.0, 5.0, 13.0, 9.0])
        self.assertTrue(torch.all(rewards[:, 5:] == 0))

    def test_long_physical_windows_retain_recent_rows(self):
        from supermimic.a2.learner import REAL_VALUE_HORIZON

        r = A2Replay(128, 1, "cpu")
        r.ptr = 0
        r.size = 128
        torch.manual_seed(19)
        _, _, _, length = r.sample_value(4096, REAL_VALUE_HORIZON)
        self.assertEqual(REAL_VALUE_HORIZON, 64)
        self.assertTrue(torch.all(length[:3072] == 64))
        self.assertEqual(int(length.min()), 1)
        self.assertEqual(int(length.max()), 64)

    def test_boundary_returns_and_termination(self):
        for length in (1, 3, 5):
            rewards = torch.ones(length, 2)
            deaths = torch.zeros_like(rewards)
            deaths[0, 1] = 1.0
            values = torch.full((length + 1, 2), 2.0)
            total, targets = scan_returns(rewards, deaths, values, 0.9, 1.0)
            expected = sum(0.9**i for i in range(length)) + 0.9**length * 2.0
            torch.testing.assert_close(total, torch.tensor([expected, 1.0]))
            torch.testing.assert_close(targets[0], total)

    def test_advance_only_after_two_complete_per_direction_checks(self):
        c = Curriculum(stage=2, level=4)
        up, down = [t.key for t in c.active]
        self.assertFalse(c.update({up: (99, 100), down: (84, 100)}))
        self.assertFalse(c.update({up: (99, 100), down: (99, 100)}))
        c = Curriculum.restore(c.state_dict())
        self.assertTrue(c.update({up: (99, 100), down: (99, 100)}))
        self.assertEqual((c.stage, c.level), (2, 5))


class SupportGateTest(unittest.TestCase):
    def test_slow_crouch_and_shank_stance_do_not_pass(self):
        from supermimic.a2.train import upright_support

        normal = dict(base_clearance=0.34, shank_support=0.0, contacts=[1, 1, 1, 1])
        self.assertTrue(upright_support(normal, True))
        self.assertFalse(upright_support(dict(normal, base_clearance=0.152), True))
        self.assertFalse(upright_support(dict(normal, shank_support=0.31), True))
        self.assertFalse(upright_support(dict(normal, contacts=[0, 1, 1, 0]), True))

    def test_saturated_actions_retain_corrective_gradient(self):
        from supermimic.a2.reward import action_cost

        raw = torch.full((1, 12), 6.5, requires_grad=True)
        action = 3.0 * torch.tanh(raw / 3.0)
        loss = action_cost(action, torch.ones(1)).sum()
        loss.backward()
        self.assertTrue(torch.all(raw.grad > 0.0))


class ComparisonTest(unittest.TestCase):
    def test_final_acceptance_fails_if_either_direction_or_prior_terrain_misses(self):
        from supermimic.a2.curriculum import BASIC
        from supermimic.a2.final_evaluation import acceptance_status

        stairs = {
            f"{name}/both": {"cases": 200, "target_passed": True}
            for name in ("stairs_up", "stairs_down")
        }
        basics = {
            f"{name}/both": {"cases": 100, "success_rate": 0.85} for name in BASIC
        }
        self.assertEqual(acceptance_status(stairs, basics)["status"], "accepted")
        stairs["stairs_down/both"]["target_passed"] = False
        self.assertEqual(
            acceptance_status(stairs, basics)["status"], "final_threshold_missed"
        )
        stairs["stairs_down/both"]["target_passed"] = True
        basics.pop("boxes/both")
        self.assertFalse(acceptance_status(stairs, basics)["basic_regression_passed"])

    def test_budget_includes_warmup_and_actual_transition_count(self):
        from supermimic.a2.voxel_comparison import matched_options

        cfg = {
            "num_envs": 64,
            "collect_steps": 3,
            "wm_window": 5,
            "voxel_size": 0.04,
            "resume": None,
            "seed": 7,
        }
        argv = matched_options(cfg, 20, (3 * 20 + 12) * 64, "/tmp/dummy")
        self.assertEqual(argv[argv.index("--warmup") + 1], "12")
        self.assertEqual(argv[argv.index("--voxel-size") + 1], "0.1")
        self.assertEqual(argv[argv.index("--seed") + 1], "7")
        self.assertIn("--match-budget", argv)
        with self.assertRaises(ValueError):
            matched_options(cfg, 20, 240, "/tmp/dummy")

    def test_paired_rates_match_by_seed_not_row_order(self):
        from supermimic.a2.voxel_comparison import paired_report

        left = [
            {
                "family": f,
                "seed": i,
                "mode": "both",
                "result": "passed" if i < 194 else "fall",
            }
            for f in ("stairs_up", "stairs_down")
            for i in range(200)
        ]
        right = [
            {**r, "result": "passed" if r["seed"] >= 3 else "fall"}
            for r in reversed(left)
        ]
        result = paired_report({"cases": left}, {"cases": right})["stairs_down"]
        self.assertEqual(
            (
                result["both_pass"],
                result["only_4cm"],
                result["only_10cm"],
                result["both_fail"],
            ),
            (191, 3, 6, 0),
        )


if __name__ == "__main__":
    unittest.main()
