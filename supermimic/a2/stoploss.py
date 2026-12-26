"""Fixed-seed S0 diagnostics and the consecutive zero-motion gate."""

from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

from supermimic.go2.mdp import normalize_xi, unflatten_state

from .geometry import CourseBatch
from .perception import ScanStream
from .reward import terms
from .voxel_comparison import write_json


def next_zero_streak(previous, counts):
    from .train import TRACK_TESTS

    if set(counts) != set(TRACK_TESTS):
        raise ValueError("S0 stop rule requires all seven command groups")
    if any(n < 100 or not 0 <= passed <= n for passed, n in counts.values()):
        raise ValueError(
            "S0 stop rule requires at least 100 completed evaluations per group"
        )
    zero = all(passed == 0 for name, (passed, _) in counts.items() if name != "stand")
    return previous + 1 if zero else 0


def _matched_returns(
    learner, geometry, start_states, actions, cmd, contacts, failures, support, device
):
    """Compare measured rewards with a five-step open-loop model from the same seed/action path."""
    from .perception import GROUP_COUNT

    n = len(actions)
    a = torch.as_tensor(np.asarray(actions), device=device)
    states = torch.as_tensor(np.asarray(start_states), device=device)
    contacts = torch.as_tensor(np.asarray(contacts), device=device).float()
    failures = torch.as_tensor(failures, device=device)
    support = torch.as_tensor(support, device=device)
    previous = torch.cat((torch.zeros_like(a[:1]), a[:-1]))
    # Start when a freshly completed scan is visible; allow the last window to be partial.
    starts = torch.arange(GROUP_COUNT - 1, n, GROUP_COUNT, device=device)
    if not len(starts):
        starts = torch.zeros(1, device=device, dtype=torch.long)
    pred = unflatten_state(states[starts])
    total_r = a.new_zeros(len(starts))
    total_p = a.new_zeros(len(starts))
    alive = a.new_ones(len(starts))
    records = 0
    for h in range(GROUP_COUNT):
        keep = starts + h < n
        if not keep.any():
            break
        ids = starts[keep] + h
        old_pred = tuple(x[: len(ids)] for x in pred)
        tiles = torch.zeros_like(ids)
        old = unflatten_state(states[ids])
        real = unflatten_state(states[ids + 1])
        xi = a.new_zeros(len(ids), 13)
        xi[:, 0] = 0.8
        g0, h0 = geometry.query(old_pred, tiles)
        pred, logits = learner.wm.predict(old_pred, a[ids], normalize_xi(xi), g0, h0)
        rg, _ = geometry.query(real, tiles)
        pg, ph = geometry.query(pred, tiles)
        c = a.new_tensor(cmd).expand(len(ids), -1)
        edge = torch.zeros_like(ids, dtype=torch.bool)
        measured = terms(
            learner.mdp,
            old,
            real,
            c,
            a[ids],
            previous[ids],
            rg,
            support[ids],
            contacts[ids],
            failures[ids],
            edge_relevant=edge,
        )
        death = learner.mdp.soft_termination(pred, ph)
        predicted = terms(
            learner.mdp,
            old_pred,
            pred,
            c,
            a[ids],
            previous[ids],
            pg,
            ph,
            logits.sigmoid(),
            death,
            edge_relevant=edge,
        )
        total_r[keep] += 0.99**h * sum(measured.values())
        total_p[keep] += 0.99**h * alive[keep] * sum(predicted.values())
        alive[keep] *= 1 - death
        records += len(ids)
    return {
        "windows": len(starts),
        "measured_steps": records,
        "real_discounted_return": float(total_r.mean()),
        "imagined_discounted_return": float(total_p.mean()),
        "mean_absolute_gap": float((total_r - total_p).abs().mean()),
    }


@torch.no_grad()
def write_s0_diagnostics(
    learner, args, iteration, *, training_metrics, record_video=False
):
    from .evaluate import Video
    from .train import TRACK_TESTS, make_environment, upright_support, velocity_errors

    directory = Path(args.run_dir) / f"s0_diagnostics_{iteration:06d}"
    directory.mkdir(parents=True, exist_ok=True)
    device = args.device
    report = {
        "iteration": iteration,
        "fixed_seeds": True,
        "cases": {},
        "training": {
            k: training_metrics[k]
            for k in ("real_reward", "imagined_reward", "real_terms", "imagined_terms")
            if k in training_metrics
        },
    }
    commands = list(TRACK_TESTS.values())
    for index, (name, cmd) in enumerate(TRACK_TESTS.items()):
        seed = 1_600_110_000 + index
        env = make_environment(
            args.backend, device=device, course="flat", asset=args.asset, seed=seed
        )
        rng = np.random.default_rng(seed)
        r = env.reset(
            seed=seed,
            lateral=rng.uniform(-0.15, 0.15),
            yaw=rng.uniform(-0.175, 0.175),
            command=cmd,
        )
        geometry = CourseBatch([env.geometry], device)
        actions, contacts, failures, support, velocities, errors, posture, torques = (
            [],
            [],
            [],
            [],
            [],
            [],
            [],
            [],
        )
        states = [r["state"]]
        history = None
        stream = ScanStream(voxel_size=args.voxel_size)
        responses = {}
        path = directory / f"{name}_{seed}.mp4"
        with ExitStack() as cleanup:
            if hasattr(env, "close"):
                cleanup.callback(env.close)
            video = None
            if record_video:
                video = Video(env, path)
                cleanup.callback(video.close)
            for tick in range(150):
                frame = stream.step(tick, env.raycast)
                obs = torch.as_tensor(r["obs"], device=device).view(1, 1, 42)
                history = (
                    obs.expand(1, 10, 42)
                    if history is None
                    else torch.cat((history[:, 1:], obs), 1)
                )
                pts = frame.points[None].to(device)
                valid = frame.valid[None].to(device)
                age = obs.new_tensor([frame.age])
                action = learner.pi(history, obs.new_tensor(cmd)[None], pts, valid, age)
                if tick in (0, 25):
                    n = len(commands)
                    alternatives = learner.pi(
                        history.expand(n, -1, -1),
                        obs.new_tensor(commands),
                        pts.expand(n, -1, -1),
                        valid.expand(n, -1),
                        age.expand(n),
                    )
                    responses[str(tick)] = dict(
                        zip(
                            TRACK_TESTS,
                            (alternatives - alternatives[:1])
                            .square()
                            .mean(-1)
                            .sqrt()
                            .cpu()
                            .tolist(),
                        )
                    )
                action = action[0].cpu().numpy()
                r = env.step(action)
                actions.append(action)
                states.append(r["state"])
                contacts.append(r["contacts"])
                support.append(r["support_height"])
                failures.append(r["outcome"] in {"fall", "off_course"})
                torques.append(np.abs(env.data.qfrc_applied[env.vidx]) / env.limits)
                state = unflatten_state(
                    torch.as_tensor(r["state"], device=device)[None]
                )
                velocities.append(learner.mdp.velocity(state)[0].cpu().numpy())
                if tick >= 25:
                    errors.append(velocity_errors(r, cmd))
                    posture.append(bool(upright_support(r, name == "stand")))
                if video and tick % 2 == 0:
                    video.write(env)
                if r["outcome"] != "active":
                    break
        a = np.asarray(actions)
        motor = np.asarray(torques)
        mae = np.mean(errors, axis=0) if errors else (None, None)
        fraction = float(np.mean(posture)) if posture else 0.0
        passed = bool(
            len(errors) == 125
            and fraction >= 0.95
            and mae[0] <= (0.07 if name == "stand" else 0.15)
            and mae[1] <= 0.22
            and r["outcome"] == "active"
        )
        measured = np.asarray(velocities)[25:]
        case = {
            "seed": seed,
            "command": list(cmd),
            "ticks": len(a),
            "outcome": r["outcome"],
            "passed": passed,
            "mean_measured_heading_vx_vy_wz": measured.mean(0).tolist()
            if len(measured)
            else None,
            "linear_mae": mae[0],
            "yaw_mae": mae[1],
            "upright_support_fraction": fraction,
            "command_action_delta_rms_relative_to_stand": responses,
            "saturated_action_fraction": float(
                (abs(a) >= 0.95 * learner.pi.action_clip).mean()
            ),
            "saturated_action_fraction_per_joint": (
                abs(a) >= 0.95 * learner.pi.action_clip
            )
            .mean(0)
            .tolist(),
            "saturated_last_motor_torque_fraction": float((motor >= 0.95).mean()),
            "action_absolute_p95": float(np.quantile(abs(a), 0.95)),
            "same_start_same_actions": _matched_returns(
                learner,
                geometry,
                states,
                actions,
                cmd,
                contacts,
                failures,
                support,
                device,
            ),
        }
        if video:
            case["video"] = path.name
        report["cases"][name] = case
        write_json(directory / "report.json", report)
    return report
