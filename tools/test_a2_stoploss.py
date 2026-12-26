import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from supermimic.a2.stoploss import next_zero_streak
from supermimic.a2.voxel_comparison import eligible_main, run


class S0StopTests(unittest.TestCase):
    def test_physical_gpu_isolation(self):
        from tools.run_a2_command_course import available_gpu

        with patch(
            "subprocess.check_output",
            return_value="0, GPU-A, 1000, 24000\n1, GPU-B, 16000, 24000\n",
        ):
            self.assertEqual(available_gpu()["uuid"], "GPU-B")
            with self.assertRaises(RuntimeError):
                available_gpu(0)

    def test_zero_and_recovery(self):
        keys = (
            "stand",
            "forward",
            "backward",
            "left",
            "right",
            "turn_left",
            "turn_right",
        )
        counts = {k: (0, 100) for k in keys}
        counts["stand"] = (100, 100)
        self.assertEqual(next_zero_streak(2, counts), 3)
        counts["right"] = (1, 100)
        self.assertEqual(next_zero_streak(2, counts), 0)
        counts["right"] = (0, 99)
        with self.assertRaises(ValueError):
            next_zero_streak(2, counts)

    def test_only_promoted_v3_main_is_eligible(self):
        ck = {
            "reward_version": "a2-command-v3",
            "args": {"voxel_size": 0.04},
            "curriculum": {"stage": 0},
        }
        self.assertFalse(eligible_main(ck))
        ck["curriculum"]["stage"] = 1
        self.assertTrue(eligible_main(ck))
        ck["reward_version"] = "a2-support-v2"
        with self.assertRaises(ValueError):
            eligible_main(ck)

    def test_pause_never_starts_a_baseline(self):
        with TemporaryDirectory() as path:
            root = Path(path)
            out = root / "comparison"
            out.mkdir()
            (root / "status.json").write_text(json.dumps({"status": "paused_s0_zero"}))
            run(root, out)
            self.assertEqual(
                json.loads((out / "status.json").read_text())["status"],
                "ineligible_4cm_paused_s0",
            )
            self.assertFalse((out / "train_10cm").exists())
