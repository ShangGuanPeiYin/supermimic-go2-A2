"""Held-out 1--5-step dynamics/contact errors on actual A2 simulation trajectories."""

import numpy as np
import torch

from supermimic.go2.mdp import normalize_xi, unflatten_state

from .geometry import CourseBatch
from .perception import ScanStream


@torch.no_grad()
def world_model_report(learner, args, iteration, cases=4, ticks=60):
    from .train import make_environment

    report = {}
    for index, family in enumerate(("flat", "stairs_up", "stairs_down")):
        sums = np.zeros((5, 5))
        valid = np.zeros(5)
        for case in range(cases):
            seed = 1_800_000_000 + 100 * index + case
            env = make_environment(
                args.backend,
                device=args.device,
                course=family,
                level=5,
                flights=2,
                asset=args.asset,
                seed=seed,
            )
            geometry = CourseBatch([env.geometry], args.device)
            stream = ScanStream(voxel_size=args.voxel_size)
            record = env.reset(
                seed=seed, lateral=np.random.default_rng(seed).uniform(-0.1, 0.1)
            )
            if family.startswith("stairs") and args.backend == "mujoco":
                # Probe starts at the first edge even when the early policy cannot walk there.
                import mujoco

                env.data.qpos[0] = 0.62
                mujoco.mj_forward(env.model, env.data)
                record = env.observe()
            states, actions, contacts = [record["state"]], [], []
            history = None
            for tick in range(ticks):
                f = stream.step(tick, env.raycast)
                obs = torch.as_tensor(record["obs"], device=args.device).view(1, 1, 42)
                history = (
                    obs.expand(-1, 10, -1)
                    if history is None
                    else torch.cat((history[:, 1:], obs), 1)
                )
                action = learner.pi(
                    history,
                    torch.as_tensor(record["command"], device=args.device)[None],
                    f.points[None].to(args.device),
                    f.valid[None].to(args.device),
                    torch.tensor([f.age], device=args.device),
                )
                record = env.step(action[0].cpu().numpy())
                actions.append(action[0])
                states.append(record["state"])
                contacts.append(record["contacts"])
                if record["outcome"] != "active":
                    break
            states = torch.as_tensor(np.stack(states), device=args.device)
            actions = torch.stack(actions)
            contacts = torch.as_tensor(np.stack(contacts), device=args.device)
            if hasattr(env, "close"):
                env.close()
            pred = unflatten_state(states[:-1])
            for h in range(1, min(len(actions), 5) + 1):
                n = len(actions) - h + 1
                pred = tuple(v[:n] for v in pred)
                ground, support = geometry.query(
                    pred, torch.zeros(n, dtype=torch.long, device=args.device)
                )
                xi = torch.zeros(n, 13, device=args.device)
                xi[:, 0] = 0.8
                pred, logits = learner.wm.predict(
                    pred, actions[h - 1 :], normalize_xi(xi), ground, support
                )
                error = learner.wm.state_error(pred, unflatten_state(states[h:]))
                # Each error is in SI units, contact error is per-foot classification error.
                values = (
                    error[:, :3].norm(dim=-1),
                    error[:, 3:6].norm(dim=-1),
                    error[:, 6:9].norm(dim=-1),
                    error[:, 12:24].abs().mean(-1),
                    ((logits > 0) != contacts[h - 1 :]).float().mean(-1),
                )
                sums[h - 1] += torch.stack([v.sum() for v in values]).cpu().numpy()
                valid[h - 1] += n
        report[family] = {}
        names = (
            "position_m",
            "orientation_rad",
            "linear_velocity_m_s",
            "joint_angle_rad",
            "contact_error_fraction",
        )
        for h in range(5):
            report[family][str(h + 1)] = dict(
                samples=int(valid[h]),
                **{
                    key: float(sums[h, i] / valid[h]) if valid[h] else None
                    for i, key in enumerate(names)
                },
            )
    return {
        "iteration": iteration,
        "cases_per_family": cases,
        "max_ticks": ticks,
        "groups": report,
    }


def main():
    import argparse
    import json
    from pathlib import Path
    from types import SimpleNamespace

    from supermimic.go2.config import TaskCfg
    from supermimic.go2.mdp import VelocityMDP

    from .curriculum import Curriculum
    from .learner import A2Learner
    from .perception import observation_signature
    from .train import TerrainRegistry, make_environment, promotion

    parser = argparse.ArgumentParser(
        description="Measure held-out physical-model errors and short S0 tracking"
    )
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--tracking-cases", type=int, default=4)
    parser.add_argument("--model-cases", type=int, default=4)
    p = parser.parse_args()
    if min(p.model_cases, p.tracking_cases) < 1:
        parser.error("case counts must be positive")
    torch.set_num_threads(2)
    ck = torch.load(p.ckpt, map_location=p.device, weights_only=True)
    a = SimpleNamespace(**ck["args"])
    a.device = p.device
    if ck["observation_contract"]["perception"] != observation_signature(a.voxel_size):
        raise ValueError("Incompatible observation contract")
    env = make_environment(a.backend, device=a.device, asset=a.asset)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=a.device)
    mdp = VelocityMDP(
        tensor(env.default_q),
        tensor(env.lower),
        tensor(env.upper),
        TaskCfg(
            target_height=env.target_height,
            min_height=0.18,
            min_upright=0.45,
            terrain_course=True,
        ),
    )
    learner = A2Learner(mdp, TerrainRegistry(a.device), a.device)
    learner.restore(ck)
    if hasattr(env, "close"):
        env.close()
    report = world_model_report(learner, a, ck["iteration"], cases=p.model_cases)
    curriculum = Curriculum()
    # Disjoint seed stream for ad hoc smoke diagnostics vs true promotion.
    curriculum.checks = 500_000
    counts, tracking = promotion(
        learner, a, curriculum, cases_per_group=p.tracking_cases
    )
    report.update(
        tracking_counts=counts, tracking_errors=tracking, checkpoint=str(p.ckpt)
    )
    p.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
