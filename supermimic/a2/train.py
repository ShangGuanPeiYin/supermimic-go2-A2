"""Train A2 on scan-bounded SuperMimic rollouts.

python -m supermimic.a2.train --num-envs 64 --device cuda:0 --run-dir logs/a2
python -m supermimic.a2.train --resume logs/a2/last.pt --iterations 10000
"""

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch

from supermimic.go2.config import TaskCfg
from supermimic.go2.mdp import VelocityMDP, unflatten_state
from supermimic.go2.train import atomic_save

from . import commands as command_sampling, reward as command_reward
from .curriculum import Course, Curriculum
from .geometry import CourseBatch
from .learner import A2Learner, REAL_VALUE_HORIZON, GAMMA
from .perception import ScanStream, observation_signature
from .replay import A2Replay


def write_status(path, value):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    for name, default in (
        ("num-envs", 64),
        ("iterations", 50000),
        ("seed", 0),
        ("warmup", 32),
        ("wm-only-iters", 500),
        ("collect-steps", 3),
        ("wm-window", 5),
        ("buffer-steps", 128),
        ("batch", 64),
        ("ckpt-every", 100),
        ("eval-every", 500),
        ("threads", 2),
    ):
        p.add_argument("--" + name, type=int, default=default)
    p.add_argument("--backend", choices=["mujoco", "newton"], default="mujoco")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--asset", help="optional A2 model file")
    p.add_argument("--run-dir", type=Path, default=Path("logs/a2"))
    p.add_argument("--resume", type=Path)
    p.add_argument("--voxel-size", type=float, default=0.04)
    p.add_argument(
        "--match-budget",
        action="store_true",
        help="Run the complete specified budget; defer final evaluation to the paired runner",
    )
    p.add_argument("--action-noise", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=2e-4)
    a = p.parse_args(argv)
    if a.resume:
        ckpt = torch.load(a.resume, map_location="cpu", weights_only=True)
        if ckpt.get("format") != "supermimic-a2-v1":
            p.error("expected a supermimic-a2-v1 checkpoint")
        p.set_defaults(**dict(ckpt["args"], run_dir=a.resume.parent, resume=a.resume))
        a = p.parse_args(argv)
    if (
        min(
            a.num_envs,
            a.iterations,
            a.collect_steps,
            a.wm_window,
            a.buffer_steps,
            a.batch,
            a.ckpt_every,
            a.eval_every,
            a.threads,
        )
        < 1
        or a.buffer_steps < a.wm_window
    ):
        p.error("positive sizes and buffer-steps >= wm-window required")
    if (
        min(a.warmup, a.wm_only_iters, a.action_noise) < 0
        or a.lr <= 0
        or a.voxel_size <= 0
    ):
        p.error("invalid optimizer, sensor, or warmup settings")
    return a


class TerrainRegistry:
    """Assign a stable ID to each terrain realization while its replay rows are alive."""

    def __init__(self, device):
        self.device, self.ids, self.courses = device, {}, []
        self.batch = None

    def register(self, key, geom):
        if key not in self.ids:
            self.ids[key] = len(self.courses)
            self.courses.append(geom)
            self.batch = None
            self.edge = torch.tensor(
                [
                    course.family in command_reward.EDGE_FAMILIES
                    for course in self.courses
                ],
                device=self.device,
            )
        return self.ids[key]

    def edge_mask(self, ids):
        return self.edge[ids]

    def query(self, state, ids):
        if self.batch is None:
            self.batch = CourseBatch(self.courses, self.device)
        return self.batch.query(state, ids)

    @staticmethod
    def feet_world(state):
        from .geometry import leg_points

        return leg_points(state)[0]


def tensor_batch(records, key, device):
    return torch.as_tensor(np.stack([r[key] for r in records]), device=device)


def make_environment(backend, device="cpu", **kwargs):
    if backend == "mujoco":
        from .environment import A2Env

        return A2Env(**kwargs)
    from .newton_env import NewtonA2Env

    return NewtonA2Env(device=device, **kwargs)


class Collector:
    def __init__(self, a, curriculum, registry, rng):
        self.a, self.curriculum, self.registry, self.rng = a, curriculum, registry, rng
        self.envs = [None] * a.num_envs
        self.streams = [ScanStream(voxel_size=a.voxel_size) for _ in self.envs]
        self.records = [None] * a.num_envs
        self.cases = [None] * a.num_envs
        self.tile_ids = [0] * a.num_envs
        self.ticks = [0] * a.num_envs
        self.sensor_rng = np.random.default_rng(rng.randrange(2**32))
        self.history = None
        self.batches = []
        self.vector_newton = (
            a.backend == "newton" and torch.device(a.device).type == "cuda"
        )
        self.assign_courses()

    def assign_courses(self):
        for _, batch in self.batches:
            batch.close()
        self.batches.clear()
        for i in range(self.a.num_envs):
            self.reset(i, reroll=True)
        if self.vector_newton:
            from .newton_batch import NewtonA2Batch

            for tile in sorted(set(self.tile_ids)):
                indices = [i for i, t in enumerate(self.tile_ids) if t == tile]
                mirrors = [self.envs[i] for i in indices]
                self.batches.append((indices, NewtonA2Batch(mirrors, self.a.device)))
        self.history = None

    def reset(self, i, reroll=False):
        case = self.curriculum.draw(self.rng)
        geom_seed = self.a.seed * 64 + (
            self.rng.randrange(16) if case.name == "boxes" else 0
        )
        if self.vector_newton and not reroll:
            case, geom_seed = self.cases[i]
        key = (case, geom_seed)
        if key != self.cases[i]:
            if self.envs[i] is not None and hasattr(self.envs[i], "close"):
                self.envs[i].close()
            self.envs[i] = make_environment(
                "mujoco" if self.vector_newton else self.a.backend,
                device=self.a.device,
                course=case.name,
                level=case.level,
                flights=case.flights,
                asset=self.a.asset,
                seed=geom_seed,
            )
            self.tile_ids[i] = self.registry.register(key, self.envs[i].geometry)
            self.cases[i] = key
        command = [0.35, 0.0, 0.0]
        if case.name == "flat":
            command = command_sampling.draw(self.rng)
        noisy = self.curriculum.stage == 3
        self.records[i] = self.envs[i].reset(
            seed=self.rng.randrange(2**31),
            lateral=self.rng.uniform(-0.15, 0.15) if noisy else 0.0,
            yaw=self.rng.uniform(-0.175, 0.175) if noisy else 0.0,
            command=command,
            friction=self.rng.uniform(0.45, 1.1) if noisy else 0.8,
        )
        self.ticks[i] = 0
        self.streams[i].reset()

    @torch.no_grad()
    def collect(self, learner, replay, steps):
        device = self.a.device
        totals = {}
        for _ in range(steps):
            old = self.records.copy()
            frames = []
            for stream, tick, env in zip(
                self.streams, self.ticks, self.envs, strict=True
            ):
                raycast = env.raycast
                if self.curriculum.stage == 3:

                    def noisy_rays(origins, dirs, env=env):
                        points, valid = env.raycast(origins, dirs)
                        err = self.sensor_rng.normal(0.0, 0.02, len(valid)).astype(
                            np.float32
                        )
                        return points + dirs * err[:, None], valid & (
                            self.sensor_rng.random(len(valid)) >= 0.02
                        )

                    raycast = noisy_rays
                frames.append(
                    stream.step(
                        tick,
                        raycast,
                        delay_ticks=self.rng.randrange(4)
                        if self.curriculum.stage == 3
                        else 0,
                        drop_packet=self.curriculum.stage == 3
                        and self.rng.random() < 0.02,
                    )
                )
            obs = learner.mdp.add_noise(tensor_batch(old, "obs", device).float())
            self.history = (
                obs[:, None].expand(-1, 10, -1).clone()
                if self.history is None
                else torch.cat((self.history[:, 1:], obs[:, None]), 1)
            )
            ticks = torch.tensor(self.ticks, device=device)
            self.history = torch.where(
                (ticks == 0)[:, None, None], obs[:, None], self.history
            )
            cmd = tensor_batch(old, "command", device).float()
            points = torch.stack([f.points for f in frames]).to(device)
            mask = torch.stack([f.valid for f in frames]).to(device)
            age = torch.tensor([f.age for f in frames], device=device)
            actions = learner.pi(self.history, cmd, points, mask, age)
            actions = (actions + self.a.action_noise * torch.randn_like(actions)).clamp(
                -3.0, 3.0
            )
            controls = actions.cpu().numpy()
            if self.batches:
                new = [None] * len(old)
                for indices, batch in self.batches:
                    for i, record in zip(
                        indices, batch.step(controls[indices]), strict=True
                    ):
                        new[i] = record
            else:
                new = [
                    env.step(action)
                    for env, action in zip(self.envs, controls, strict=True)
                ]
            done = torch.tensor([s["outcome"] != "active" for s in new], device=device)
            xi = torch.zeros((len(old), 13), device=device)
            xi[:, 0] = torch.as_tensor(
                [getattr(env, "friction", 0.75) for env in self.envs], device=device
            )
            transition = dict(
                s=tensor_batch(old, "state", device).float(),
                s1=tensor_batch(new, "state", device).float(),
                a=actions,
                a_prev=tensor_batch(old, "obs", device)[:, -12:],
                xi=xi,
                obs=obs,
                command=cmd,
                command1=tensor_batch(new, "command", device).float(),
                remaining=torch.full_like(ticks, 250),
                ep_step=ticks,
                r=torch.zeros_like(age),
                done=done,
                timeout=torch.tensor(
                    [s["outcome"] == "timeout" for s in new], device=device
                ),
                term=torch.tensor(
                    [s["outcome"] in ("fall", "off_course") for s in new], device=device
                ),
                terrain_id=torch.tensor(self.tile_ids, device=device),
                support=tensor_batch(old, "support_height", device).float(),
                support1=tensor_batch(new, "support_height", device).float(),
                contacts1=tensor_batch(new, "contacts", device),
                clearance=tensor_batch(old, "clearances", device),
                clearance_valid=tensor_batch(old, "clearance_mask", device),
                episode_id=torch.tensor([f.episode_id for f in frames], device=device),
                packet_id=torch.tensor([f.packet_id for f in frames], device=device),
                packet_age=age,
            )
            state1 = unflatten_state(transition["s1"])
            geo, support = self.registry.query(state1, transition["terrain_id"])
            parts = command_reward.terms(
                learner.mdp,
                unflatten_state(transition["s"]),
                state1,
                cmd,
                actions,
                transition["a_prev"],
                geo,
                transition["support1"],
                transition["contacts1"].float(),
                transition["term"],
                edge_relevant=self.registry.edge_mask(transition["terrain_id"]),
            )
            transition["r"] = sum(parts.values())
            for key, val in parts.items():
                totals[key] = totals.get(key, 0.0) + val.mean()
            replay.add(transition, frames)
            learner.observe(transition)
            self.records = new
            for i, state in enumerate(new):
                self.ticks[i] += 1
                if state["outcome"] != "active":
                    self.reset(i)
            for indices, batch in self.batches:
                local_reset = [j for j, i in enumerate(indices) if self.ticks[i] == 0]
                if local_reset:
                    batch.reset(local_reset)

        return {k: v / steps for k, v in totals.items()}


TRACK_TESTS = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.40, 0.0, 0.0),
    "backward": (-0.30, 0.0, 0.0),
    "left": (0.0, 0.25, 0.0),
    "right": (0.0, -0.25, 0.0),
    "turn_left": (0.0, 0.0, 0.60),
    "turn_right": (0.0, 0.0, -0.60),
}


def upright_support(record, standing):
    """Measured control ticks must show nominal body support throughout the tracking test."""
    return (
        record["base_clearance"] >= 0.26
        and record["shank_support"] < 0.10
        and np.count_nonzero(record["contacts"]) >= (3 if standing else 1)
    )


def velocity_errors(record, command):
    """Velocity command is in horizontal heading coordinates."""
    state = record["state"]
    w, x, y, z = state[3:7]
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = state[7:9]
    return (
        math.hypot(c * vx + s * vy - command[0], -s * vx + c * vy - command[1]),
        abs(state[12] - command[2]),
    )


@torch.no_grad()
def promotion(learner, a, curriculum, cases_per_group=100):
    """Independent held-out stage tests, batched for a single policy forward per tick."""
    counts, tracking = {}, {}
    cases = (
        [(Course("flat"), name, cmd) for name, cmd in TRACK_TESTS.items()]
        if curriculum.stage == 0
        else [(case, case.key, (0.35, 0.0, 0.0)) for case in curriculum.active]
    )
    for case_index, (case, name, cmd) in enumerate(cases):
        passed = 0
        total_error = np.zeros(2)
        error_count = 0
        for start in range(0, cases_per_group, 32):
            count = min(32, cases_per_group - start)
            envs, streams, records = [], [], []
            for offset in range(count):
                seed = (
                    1_000_000_000
                    + 1000 * curriculum.checks
                    + 100 * case_index
                    + start
                    + offset
                )
                rng = random.Random(seed)
                env = make_environment(
                    a.backend,
                    device=a.device,
                    course=case.name,
                    level=case.level,
                    flights=case.flights,
                    asset=a.asset,
                    seed=seed,
                )
                envs.append(env)
                streams.append(ScanStream(voxel_size=a.voxel_size))
                records.append(
                    env.reset(
                        seed=seed,
                        lateral=rng.uniform(-0.15, 0.15),
                        yaw=rng.uniform(-0.175, 0.175),
                        command=cmd,
                    )
                )
            active = np.ones(count, dtype=bool)
            errors = np.zeros((count, 2))
            posture_ok = np.zeros(count, dtype=int)
            samples = np.zeros(count, dtype=int)
            history = None
            for tick in range(150 if curriculum.stage == 0 else 1500):
                indices = np.flatnonzero(active)
                if not len(indices):
                    break
                frames = [streams[i].step(tick, envs[i].raycast) for i in indices]
                rows = [records[i] for i in indices]
                obs = tensor_batch(rows, "obs", a.device).float()
                if history is None:
                    history = obs[:, None].expand(-1, 10, -1).clone()
                else:
                    history[indices] = torch.cat(
                        (history[indices, 1:], obs[:, None]), 1
                    )
                actions = (
                    learner.pi(
                        history[indices],
                        tensor_batch(rows, "command", a.device).float(),
                        torch.stack([f.points for f in frames]).to(a.device),
                        torch.stack([f.valid for f in frames]).to(a.device),
                        torch.tensor([f.age for f in frames], device=a.device),
                    )
                    .cpu()
                    .numpy()
                )
                for i, action in zip(indices, actions, strict=True):
                    records[i] = envs[i].step(action)
                    if curriculum.stage == 0 and tick >= 25:
                        errors[i] += velocity_errors(records[i], cmd)
                        posture_ok[i] += upright_support(records[i], name == "stand")
                        samples[i] += 1
                    if records[i]["outcome"] != "active":
                        active[i] = False
                        if curriculum.stage != 0:
                            passed += records[i]["outcome"] == "passed"
            if curriculum.stage == 0:
                avg = errors / np.maximum(1, samples[:, None])
                # Evaluate only after 0.5 s settling; survival must span all 3 s.
                linear_limit = 0.07 if name == "stand" else 0.15
                passed += int(
                    np.sum(
                        active
                        & (samples == 125)
                        & (posture_ok >= 0.95 * samples)
                        & (avg[:, 0] <= linear_limit)
                        & (avg[:, 1] <= 0.22)
                    )
                )
                total_error += errors.sum(0)
                error_count += int(samples.sum())
            for env in envs:
                if hasattr(env, "close"):
                    env.close()
        counts[name] = (passed, cases_per_group)
        if curriculum.stage == 0:
            tracking[name] = {
                "linear_mae_m_s": float(total_error[0] / max(1, error_count)),
                "yaw_mae_rad_s": float(total_error[1] / max(1, error_count)),
                "measured_steps": error_count,
            }
    return counts, tracking


def main(argv=None):
    a = parse_args(argv)
    a.run_dir = Path(a.run_dir)
    a.run_dir.mkdir(exist_ok=True, parents=True)
    if (a.run_dir / "last.pt").exists() and not a.resume:
        raise FileExistsError("existing run; pass --resume or choose a new directory")
    save_args = {k: str(v) if isinstance(v, Path) else v for k, v in vars(a).items()}
    torch.set_num_threads(a.threads)
    device = torch.device(a.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
    torch.manual_seed(a.seed)
    rng = random.Random(a.seed)
    curriculum = Curriculum()
    checkpoint = (
        torch.load(a.resume, map_location="cpu", weights_only=True)
        if a.resume
        else None
    )
    first, sim_steps = 0, 0
    if checkpoint is not None:
        first, sim_steps = checkpoint["iteration"], checkpoint["sim_steps"]
        if a.iterations <= first:
            raise ValueError("--iterations must exceed resumed iteration")
        curriculum = Curriculum.restore(checkpoint["curriculum"])
        rng.setstate(checkpoint["rng_python"])
    training_contract = {
        "reward": command_reward.contract(),
        "physical_value": {
            "horizon": REAL_VALUE_HORIZON,
            "sampling": "75% starts with a full chronological window when available; 25% uniform including latest",
            "gamma": GAMMA,
            "lambda": 1.0,
            "bootstrap": "replay end, horizon, or timeout; no bootstrap at success or failure",
        },
        "commands": command_sampling.contract(),
    }
    if (
        checkpoint is not None
        and checkpoint.get("training_contract") != training_contract
    ):
        raise ValueError(
            "Training reward or command contract differs; start a fresh v3 run"
        )
    zero_streak = int(checkpoint.get("zero_streak", 0)) if checkpoint else 0
    last_promotion = checkpoint.get("last_promotion", {}) if checkpoint else {}
    registry = TerrainRegistry(a.device)
    collector = Collector(a, curriculum, registry, rng)
    env = collector.envs[0]
    from .environment import JOINTS
    from .perception import ORIGINS

    contract = {
        "format": "a2-dual-lidar-v1",
        "joint_order": list(JOINTS),
        "asset_sha256": hashlib.sha256(env.asset.read_bytes()).hexdigest(),
        "sensor_origins": [list(p) for p in ORIGINS],
        "voxel_size": a.voxel_size,
        "group_period_s": 0.02,
        "groups_per_packet": 5,
        "points_per_group": 70,
        "history_frames": 10,
        "proprio_width": 42,
        "point_fields": ["x", "y", "z", "group_age", "sensor_id"],
        "backend": a.backend,
        "perception": observation_signature(a.voxel_size),
    }
    if checkpoint is not None and checkpoint["observation_contract"] != contract:
        raise ValueError(
            "asset, backend or observation contract differs from resumed checkpoint"
        )
    (a.run_dir / "args.json").write_text(json.dumps(save_args, indent=2) + "\n")
    (a.run_dir / "process.json").write_text(
        json.dumps({"pid": os.getpid(), "device": a.device}) + "\n"
    )
    write_status(a.run_dir / "training_contract.json", training_contract)
    tensor = lambda x: torch.as_tensor(x, dtype=torch.float32, device=device)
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
    learner = A2Learner(mdp, registry, device, lr=a.lr)
    if checkpoint is not None:
        learner.restore(checkpoint)
        torch.set_rng_state(checkpoint["rng_cpu"])
        if device.type == "cuda" and checkpoint.get("rng_cuda") is not None:
            torch.cuda.set_rng_state(checkpoint["rng_cuda"], device)
    replay = A2Replay(a.buffer_steps, a.num_envs, device)
    collector.collect(learner, replay, max(a.warmup, a.wm_window))
    sim_steps += max(a.warmup, a.wm_window) * a.num_envs
    with (a.run_dir / "train.jsonl").open("a", buffering=1) as log:
        for iteration in range(first + 1, a.iterations + 1):
            started = time.perf_counter()
            real_terms = collector.collect(learner, replay, a.collect_steps)
            sim_steps += a.num_envs * a.collect_steps
            metrics = learner.wm_update(replay, a.batch, a.wm_window)
            if iteration > a.wm_only_iters:
                metrics.update(learner.policy_update(replay, a.batch))
            else:
                metrics.update(learner.prefit_value(replay, a.batch))
            imagined = metrics.pop("imagined_terms", None)
            row = {key: float(value) for key, value in metrics.items()}
            row["real_terms"] = {k: float(v) for k, v in real_terms.items()}
            row["real_reward"] = sum(row["real_terms"].values())
            if imagined is not None:
                row["imagined_terms"] = {k: float(v) for k, v in imagined.items()}
            row.update(
                iteration=iteration,
                stage=curriculum.stage,
                level=curriculum.level,
                sim_steps=sim_steps,
                backend=a.backend,
                num_envs=a.num_envs,
                transitions_per_second=a.num_envs
                * a.collect_steps
                / (time.perf_counter() - started),
            )
            if device.type == "cuda":
                free, total = torch.cuda.mem_get_info(device)
                row.update(
                    peak_torch_bytes=torch.cuda.max_memory_allocated(device),
                    gpu_free_fraction=free / total,
                )
            if iteration % a.eval_every == 0:
                from .diagnostics import world_model_report

                wm_report = world_model_report(learner, a, iteration)
                (a.run_dir / f"wm_{iteration:06d}.json").write_text(
                    json.dumps(wm_report, indent=2)
                )
                counts, tracking = promotion(learner, a, curriculum)
                row["tracking"] = tracking
                row["promotion_counts"] = counts
                last_promotion = {
                    "iteration": iteration,
                    "counts": counts,
                    "tracking": tracking,
                }
                if curriculum.stage == 0:
                    from .stoploss import next_zero_streak

                    zero_streak = next_zero_streak(zero_streak, counts)
                    row["zero_streak"] = zero_streak
                row["advanced"] = curriculum.update(
                    counts, TRACK_TESTS if curriculum.stage == 0 else None
                )
                if (
                    row["advanced"]
                    and collector.vector_newton
                    and not curriculum.completed
                ):
                    # New geometry starts new episodes. Prevent supervised rollouts crossing this cut.
                    replay.data["done"][(replay.ptr - 1) % replay.capacity].fill_(True)
                    collector.assign_courses()
            should_pause = row.get("zero_streak", 0) >= 3
            if iteration % 250 == 0 and curriculum.stage == 0 and not should_pause:
                from .stoploss import write_s0_diagnostics

                write_s0_diagnostics(learner, a, iteration, training_metrics=row)
            line = json.dumps(row, allow_nan=False)
            log.write(line + "\n")
            if (
                iteration == first + 1
                or iteration % 10 == 0
                or iteration == a.iterations
            ):
                print(line, flush=True)
            if (
                iteration == first + 1
                or iteration % a.ckpt_every == 0
                or iteration == a.iterations
                or should_pause
                or row.get("advanced")
            ):
                saved = dict(
                    learner.checkpoint(),
                    reward_version=command_reward.CFG.version,
                    training_contract=training_contract,
                    zero_streak=zero_streak,
                    last_promotion=last_promotion,
                    format="supermimic-a2-v1",
                    args=save_args,
                    iteration=iteration,
                    sim_steps=sim_steps,
                    curriculum=curriculum.state_dict(),
                    observation_contract=contract,
                    rng_python=rng.getstate(),
                    rng_cpu=torch.get_rng_state(),
                    rng_cuda=torch.cuda.get_rng_state(device)
                    if device.type == "cuda"
                    else None,
                )
                atomic_save(saved, a.run_dir / f"ckpt_{iteration:06d}.pt")
                atomic_save(saved, a.run_dir / "last.pt")
            if should_pause:
                write_status(
                    a.run_dir / "status.json",
                    {
                        "status": "paused_s0_zero",
                        "iteration": iteration,
                        "zero_streak": zero_streak,
                        "last_promotion": last_promotion,
                    },
                )
                from .stoploss import write_s0_diagnostics

                write_s0_diagnostics(
                    learner, a, iteration, training_metrics=row, record_video=True
                )
                return
            if curriculum.completed and not a.match_budget:
                from .final_evaluation import final_evaluation

                status_path = a.run_dir / "status.json"
                write_status(
                    status_path,
                    {"status": "final_evaluation_running", "iteration": iteration},
                )
                try:
                    acceptance = final_evaluation(
                        a.run_dir / f"ckpt_{iteration:06d}.pt", a
                    )
                except Exception as error:
                    write_status(
                        status_path,
                        {"status": "final_evaluation_error", "error": str(error)},
                    )
                    raise
                write_status(status_path, acceptance)
                break
        else:
            write_status(
                a.run_dir / "status.json",
                {
                    "status": (
                        "budget_matched"
                        if a.match_budget
                        else "iteration_limit_without_final_acceptance"
                    ),
                    "iteration": a.iterations,
                    "curriculum": curriculum.state_dict(),
                },
            )


if __name__ == "__main__":
    main()
