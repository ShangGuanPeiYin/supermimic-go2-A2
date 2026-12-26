"""Evaluate reference actions on A2 physics and inspect the trained WM/critic off-policy.

The reference controller is used exclusively by this standalone CPU diagnostic.
Run from the repository root with python -m tools.audit_a2_reward --help.
"""

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from supermimic.a2.environment import A2Env, JOINTS
from supermimic.a2.export import load_policy
from supermimic.a2.geometry import CourseBatch, leg_points, FOOT_RADIUS
from supermimic.a2.learner import A2Learner
from supermimic.a2.perception import ScanStream
from supermimic.a2.reward import contract, terms
from supermimic.a2.train import TRACK_TESTS, velocity_errors
from supermimic.go2.config import TaskCfg
from supermimic.go2.mdp import normalize_xi, unflatten_state, VelocityMDP


def tensor(array):
    return torch.as_tensor(np.asarray(array), dtype=torch.float32)


def load_eth(adapter, path):
    spec = importlib.util.spec_from_file_location("reference_eth_actor", adapter)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.EthActor.load(path, "cpu")


def feedback(controller, record, history, frame, actors):
    obs = record["obs"]
    if controller == "zero":
        return np.zeros(12, dtype=np.float32)
    if controller == "eth":
        # Verified reference order: IMU angular velocity, gravity, cmd, offsets, qdot, executed action.
        packed = np.r_[obs[24:30], record["command"], obs[:24], obs[30:]]
        return actors["eth"](tensor(packed)[None])[0].numpy()
    return actors[controller](
        history,
        tensor(record["command"])[None],
        frame.points[None],
        frame.valid[None],
        tensor([frame.age]),
    )[0].numpy()


def play(env, controller, count, actors, stream, history):
    record = env.observe()
    rows = [record]
    actions = []
    clipped = 0
    for _ in range(count):
        frame = stream.step(env.ticks, env.raycast)
        obs = tensor(record["obs"])[None, None]
        history = (
            obs.expand(1, 10, -1)
            if history is None
            else torch.cat([history[:, 1:], obs], 1)
        )
        raw = feedback(controller, record, history, frame, actors)
        a = np.clip(raw, -3, 3)
        clipped += int((a != raw).any())
        record = env.step(a)
        actions.append(a)
        rows.append(record)
        if record["outcome"] != "active":
            break
    return rows, actions, history, clipped


def original_v2(mdp, old, state, cmd, action, prev, g, h, c, death):
    """Frozen measured-reward formula from the a2-support-v2 experiment."""
    base = mdp.reward(state, cmd, action, prev, support=h)
    feet, shanks = g[:, :12].reshape(-1, 4, 3), g[:, 12:].reshape(-1, 4, 3)
    dv = (leg_points(state)[0] - leg_points(old)[0]) / 0.02
    speed = cmd[:, :2].norm(dim=-1)
    along = (mdp.velocity(state)[:, :2] * cmd[:, :2]).sum(-1) / speed.clamp_min(0.1)
    forward = torch.where(
        speed > 0.1, torch.minimum(along.clamp_min(-1.0), speed + 0.15), 0.0
    )
    stand = (cmd.abs().amax(-1) < 0.02).float()
    rate = (
        0.25 * forward
        - 0.25 * ((0.035 - feet[..., 1]).clamp(0.0, 0.1) / 0.035 * c).mean(-1)
        - 0.2 * (F.softplus((0.035 - shanks[..., 0]) * 80.0) / 4.0).mean(-1)
        - 0.1 * (dv[..., :2].square().sum(-1) * c).mean(-1)
        - (0.10 + 0.25 * stand) * action.square().mean(-1)
    )
    return base + 0.02 * rate - death.float()


def value(learner, state, prev, cmd, xi, g, h):
    timers = torch.full((len(cmd),), 250)
    t = dict(command=cmd, xi=xi, remaining=timers)
    return learner.critic(learner._critic_features(state, prev, t, g, h))


def score(learner, geometry, rows, actions, model_objective):
    raw = tensor([r["state"] for r in rows])
    old, state = unflatten_state(raw[:-1]), unflatten_state(raw[1:])
    a = tensor(actions)
    prev = tensor([r["obs"][-12:] for r in rows[:-1]])
    cmd = tensor([r["command"] for r in rows[:-1]])
    n = len(a)
    ids = torch.zeros(n, dtype=torch.long)
    geo, h_model = geometry.query(state, ids)
    h = tensor([r["support_height"] for r in rows[1:]])
    contact = tensor([r["contacts"] for r in rows[1:]])
    terminal = tensor([r["outcome"] in ("fall", "off_course") for r in rows[1:]])
    breakdown = terms(
        learner.mdp,
        old,
        state,
        cmd,
        a,
        prev,
        geo,
        h,
        contact,
        terminal,
        edge_relevant=torch.zeros(n, dtype=torch.bool),
    )
    real_v3 = sum(breakdown.values())
    real_v2 = original_v2(
        learner.mdp, old, state, cmd, a, prev, geo, h, contact, terminal
    )
    pred = unflatten_state(raw[:1])
    tile = ids[:1]
    xi = torch.zeros(1, 13)
    xi[:, 0] = 0.8
    h_stance = tensor([rows[0]["support_height"]])
    ground, support = geometry.query(pred, tile)
    v_before = value(learner, pred, prev[:1], cmd[:1], xi, ground, h_stance).item()
    # Reference physical multi-step targets. Absorbing failures contribute once.
    measured_prefix = {}
    weights = 0.99 ** torch.arange(n)
    for requested in (1, 5, 16, 32, 64, 150):
        j = min(requested, n) - 1
        following = unflatten_state(raw[j + 1 : j + 2])
        boundary_value = value(
            learner,
            following,
            a[j : j + 1],
            cmd[j : j + 1],
            xi,
            geo[j : j + 1],
            h[j : j + 1],
        ).item()
        v3 = float((weights[: j + 1] * real_v3[: j + 1]).sum())
        v2 = float((weights[: j + 1] * real_v2[: j + 1]).sum())
        bootstrap = 0.0 if terminal[j].item() else 0.99 ** (j + 1) * boundary_value
        measured_prefix[str(requested)] = dict(
            steps=j + 1,
            reward_v2=v2,
            reward_v3=v3,
            trained_objective_with_bootstrap=(v2 if model_objective == "v2" else v3)
            + bootstrap,
            bootstrap=bootstrap,
            terminal=bool(terminal[j].item()),
        )
    horizons = []
    real3 = imag3 = real2 = imag2 = 0.0
    alive = 1.0
    for i in range(min(5, n)):
        next_s, logits = learner.wm.predict(
            pred, a[i : i + 1], normalize_xi(xi), ground, support
        )
        ground, support = geometry.query(next_s, tile)
        z_foot = leg_points(next_s)[0][..., 2] - FOOT_RADIUS
        on = logits > 0
        h_stance = torch.where(
            on.any(-1),
            support.clamp(
                z_foot.masked_fill(~on, torch.inf).amin(-1),
                z_foot.masked_fill(~on, -torch.inf).amax(-1),
            ),
            h_stance,
        )
        death = learner.mdp.soft_termination(next_s, h_stance)
        w = 0.99**i
        rs = unflatten_state(raw[i + 1 : i + 2])
        current = slice(i, i + 1)
        pred_args = (
            learner.mdp,
            pred,
            next_s,
            cmd[current],
            a[current],
            prev[current],
            ground,
            h_stance,
            logits.sigmoid(),
            death,
        )
        im3 = sum(
            terms(*pred_args, edge_relevant=torch.tensor([False])).values()
        ).item()
        im2 = original_v2(*pred_args).item()
        target_v = value(
            learner, rs, a[current], cmd[current], xi, geo[current], h[current]
        ).item()
        pred_v = value(
            learner, next_s, a[current], cmd[current], xi, ground, h_stance
        ).item()
        real3 += w * real_v3[i].item()
        real2 += w * real_v2[i].item()
        imag3 += w * alive * im3
        imag2 += w * alive * im2
        alive *= 1.0 - death.item()
        weight = 0.99 ** (i + 1)
        score_real = (real2 if model_objective == "v2" else real3) + weight * (
            1 - terminal[i].item()
        ) * target_v
        score_imag = (
            imag2 if model_objective == "v2" else imag3
        ) + weight * alive * pred_v
        delta = learner.wm.state_error(next_s, rs).squeeze(0)
        horizons.append(
            dict(
                h=i + 1,
                real_reward_v3=real3,
                imag_reward_v3=imag3,
                real_reward_v2=real2,
                imag_reward_v2=imag2,
                delta_v_real=score_real - v_before,
                delta_v_imag=score_imag - v_before,
                next_value_real_state=target_v,
                next_value_imag_state=pred_v,
                position_error_m=float(delta[:3].norm()),
                rotation_error_rad=float(delta[3:6].norm()),
                linear_velocity_error_m_s=float(delta[6:9].norm()),
                joint_mae_rad=float(delta[12:24].abs().mean()),
                contact_mismatch_fraction=float(
                    (on != contact[current].bool()).float().mean()
                ),
            )
        )
        pred = next_s
    return dict(
        return_v3=float(real_v3.sum()),
        return_v2=float(real_v2.sum()),
        value_initial=v_before,
        measured_prefix=measured_prefix,
        physical_terms_v3={k: float(v.sum()) for k, v in breakdown.items()},
        horizons=horizons,
    )


def summarize(report):
    """Paired physical/imagined preferences by phase; never pool command directions."""
    groups = {}
    for row in report["cases"]:
        groups.setdefault((row["phase"], row["seed"], row["command"]), {})[
            row["controller"]
        ] = row
    output = {}
    for (phase, seed, command), controllers in groups.items():
        if "eth" not in controllers or "zero" not in controllers:
            continue
        reference, baseline = controllers["eth"], controllers["zero"]
        for step, ref in reference["measured_prefix"].items():
            zero = baseline["measured_prefix"][step]
            row = dict(seed=seed, command=command)
            for key in ("reward_v2", "reward_v3", "trained_objective_with_bootstrap"):
                row[key] = ref[key] - zero[key]
            i = int(step) - 1
            if i < min(len(reference["horizons"]), len(baseline["horizons"])):
                for key in ("imag_reward_v3", "delta_v_imag"):
                    row[key] = (
                        reference["horizons"][i][key] - baseline["horizons"][i][key]
                    )
            output.setdefault(phase, {}).setdefault(step, []).append(row)
    return {
        "unit": "reference controller minus idle controller on identical physical starts",
        "groups": output,
    }


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--checkpoint",
        type=Path,
        required=True,
        help="WM, critic and current controller",
    )
    p.add_argument("--crouch-checkpoint", required=True, type=Path)
    p.add_argument(
        "--eth-adapter", required=True, type=Path, help="Local reference eth_actor.py"
    )
    p.add_argument("--eth-weights", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument(
        "--handoff-after",
        type=int,
        choices=range(1, 150),
        metavar="STEPS",
        help="After this action prefix, switch all branches to the same trained policy",
    )

    p.add_argument("--seeds", nargs="+", type=int, default=[913001, 913002])
    args = p.parse_args()
    torch.set_num_threads(1)
    ck = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    eth = load_eth(args.eth_adapter, args.eth_weights)
    actors = dict(
        eth=eth,
        current=load_policy(args.checkpoint),
        crouch=load_policy(args.crouch_checkpoint),
    )
    env = A2Env()
    geo = CourseBatch([env.geometry], "cpu")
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
    learner = A2Learner(mdp, geo, "cpu")
    learner.wm.load_state_dict(ck["wm"])
    learner.critic.load_state_dict(ck["critic"])
    obj = "v2" if ck.get("reward_version") == "a2-support-v2" else "v3"
    report = dict(
        checkpoint=str(args.checkpoint),
        handoff_after=args.handoff_after,
        iteration=ck["iteration"],
        critic_training_objective=obj,
        files={
            key: dict(
                path=str(path.resolve()),
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            )
            for key, path in {
                "eth": args.eth_weights,
                "eth_adapter": args.eth_adapter,
                "old_crouch": args.crouch_checkpoint,
                "checkpoint": args.checkpoint,
            }.items()
        },
        joint_order=list(JOINTS),
        joint_action_scale_rad=0.25,
        action_clip=3.0,
        v3=contract(),
        horizon_protocol="replay actual clipped actions open loop into WM; aggregate discounted rewards with soft model survival, compare same-critic bootstrapped scores; flat terrain",
        cases=[],
    )
    for cmd_name, cmd in TRACK_TESTS.items():
        for seed in args.seeds:
            for phase, prefix, warm_ticks in [
                ("reset", "zero", 0),
                ("settled", "zero", 54),
                ("gait", "eth", 54),
            ]:
                commands = (0.0, 0.0, 0.0) if prefix == "zero" else cmd
                e = A2Env()
                e.reset(
                    seed=seed,
                    lateral=np.random.default_rng(seed).uniform(-0.09, 0.09),
                    yaw=np.random.default_rng(seed + 1).uniform(-0.12, 0.12),
                    command=commands,
                )
                stream = ScanStream()
                _, _, hist, _ = play(e, prefix, warm_ticks, actors, stream, None)
                e.command[:] = cmd
                if e.outcome != "active":
                    raise ValueError("invalid common start")
                # Same solved contact state, PD feedback, lagged point stream and observation history.
                saved_data = copy.copy(e.data)
                attrs = {
                    k: copy.deepcopy(getattr(e, k))
                    for k in (
                        "ticks",
                        "stationary",
                        "shank_steps",
                        "support_height",
                        "failure_reason",
                        "mid_passed",
                        "stopping",
                        "outcome",
                        "last_action",
                        "command",
                    )
                }
                for controller in ("eth", "zero", "crouch", "current"):
                    e.data = copy.copy(saved_data)
                    for k, v in attrs.items():
                        setattr(e, k, copy.deepcopy(v))
                    branch_stream = copy.deepcopy(stream)
                    prefix = args.handoff_after or 150
                    rows, actions, branch_hist, clipped = play(
                        e, controller, prefix, actors, branch_stream, hist
                    )
                    if prefix < 150 and e.outcome == "active":
                        next_rows, next_actions, _, clipped_after = play(
                            e,
                            "current",
                            150 - prefix,
                            actors,
                            branch_stream,
                            branch_hist,
                        )
                        rows.extend(next_rows[1:])
                        actions.extend(next_actions)
                        clipped += clipped_after
                    metrics = score(learner, geo, rows, actions, obj)
                    errors = [velocity_errors(r, cmd) for r in rows[1:]]
                    metrics.update(
                        command=cmd_name,
                        controller=controller,
                        seed=seed,
                        phase=phase,
                        ticks=len(actions),
                        outcome=rows[-1]["outcome"],
                        failure_reason=rows[-1]["failure_reason"],
                        action_clip_ticks=clipped,
                        linear_mae_m_s=float(np.mean([e[0] for e in errors])),
                        yaw_mae_rad_s=float(np.mean([e[1] for e in errors])),
                        steady_linear_mae_m_s=(
                            float(np.mean([e[0] for e in errors[25:]]))
                            if len(errors) > 25
                            else None
                        ),
                    )
                    report["cases"].append(metrics)
        print(cmd_name, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False))
    args.output.with_suffix(".margins.json").write_text(
        json.dumps(summarize(report), indent=2, allow_nan=False)
    )


if __name__ == "__main__":
    main()
