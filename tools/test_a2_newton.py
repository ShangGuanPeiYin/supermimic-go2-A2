"""Optional physics test in the pinned Newton environment; select GPU via A2_NEWTON_DEVICE."""
import importlib.util
import os
import unittest

import numpy as np

from supermimic.a2.environment import DEFAULT_XML


@unittest.skipUnless(importlib.util.find_spec("newton") and DEFAULT_XML.is_file(),
                     "install the pinned Newton environment and A2 asset")
class NewtonA2Tests(unittest.TestCase):
    def test_stance_scans_motion_and_reset(self):
        from supermimic.a2.newton_env import NewtonA2Env
        from supermimic.a2.perception import ScanStream

        device = os.environ.get("A2_NEWTON_DEVICE", "cpu")
        env = NewtonA2Env(course="stairs_up", level=5, flights=2, device=device)
        stream = ScanStream()
        for i in range(25):
            scan = stream.step(i, env.raycast)
            obs = env.step(np.zeros(12))
        self.assertEqual(obs["outcome"], "active")
        self.assertTrue(np.isfinite(obs["state"]).all())
        self.assertTrue(.2 < obs["state"][2] < .5)
        self.assertGreater(scan.valid.sum().item(), 10)
        self.assertGreaterEqual(obs["contacts"].sum(), 3)
        neutral = obs["state"][13:25].copy()
        a = np.zeros(12)
        a[1] = 0.75
        for _ in range(3):
            obs = env.step(a)
        self.assertGreater(obs["state"][14] - neutral[1], .005)
        env.reset(lateral=.08, yaw=.1, friction=.55)
        np.testing.assert_allclose(env.step(np.zeros(12))["state"][1], .08, atol=.02)

    @unittest.skipUnless(os.environ.get("A2_NEWTON_DEVICE","").startswith("cuda"), "requires CUDA")
    def test_shared_solver_and_partial_reset(self):
        from supermimic.a2.environment import A2Env
        from supermimic.a2.newton_batch import NewtonA2Batch
        from supermimic.a2.newton_env import NewtonA2Env
        from time import perf_counter

        device = os.environ["A2_NEWTON_DEVICE"]
        mirrors = [A2Env(), A2Env()]
        batch = NewtonA2Batch(mirrors,device=device)
        single = NewtonA2Env(device=device)
        actions = np.zeros((2,12))
        actions[1, 1] = .1
        for _ in range(15):
            rows = batch.step(actions)
            row = single.step(actions[0])
        np.testing.assert_allclose(rows[0]["state"],row["state"],rtol=.02,atol=.01)
        np.testing.assert_equal(rows[0]["contacts"],row["contacts"])
        self.assertGreater(np.max(np.abs(rows[0]["state"]-rows[1]["state"])),.002)
        mirrors[1].reset(lateral=.15,yaw=.1,friction=.6)
        batch.reset([1])
        rows = batch.step(actions)
        self.assertGreater(rows[1]["state"][1],.12)
        self.assertLess(abs(rows[0]["state"][1]),.02)
        self.assertEqual(mirrors[0].ticks,16)
        self.assertEqual(mirrors[1].ticks,1)
        native = A2Env()
        for label, fn in (("scalar Newton",lambda:single.step(actions[0])),
                          ("two-world Newton",lambda:batch.step(actions)),
                          ("scalar native",lambda:native.step(actions[0]))):
            start=perf_counter()
            for _ in range(20):
                fn()
            print(label,"20 control ticks wall seconds",perf_counter()-start)
        batch.close()


if __name__ == "__main__":
    unittest.main()
