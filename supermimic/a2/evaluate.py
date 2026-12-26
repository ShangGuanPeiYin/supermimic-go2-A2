"""Evaluate or play an A2 policy on reproducible, held-out physical routes."""

import argparse
import hashlib
from collections import Counter
from contextlib import ExitStack
import json
import math
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import time

import numpy as np
import torch

from .geometry import FAMILIES
from .perception import ScanStream

MODES = ("both", "no_front", "no_rear", "empty", "shuffled")
FINAL_SEED = 2_000_000_000


def wilson(passed, total):
    z = 1.959963984540054
    p = passed / total
    scale = 1.0 + z * z / total
    center = (p + z * z / (2 * total)) / scale
    delta = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / scale
    return [max(0.0, center - delta), min(1.0, center + delta)]


class Video:
    """Stream RGB frames to ffmpeg without retaining a full episode in memory."""

    def __init__(self, env, path):
        import mujoco

        self.renderer = mujoco.Renderer(env.model, height=360, width=480)
        self.cam = mujoco.MjvCamera()
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 105.0, -15.0, 2.65
        path.parent.mkdir(parents=True, exist_ok=True)
        self.proc = subprocess.Popen(
            [
                "ffmpeg",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                "480x360",
                "-r",
                "25",
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )

    def write(self, env):
        self.cam.lookat[:] = env.data.qpos[:3]
        self.renderer.update_scene(env.data, camera=self.cam)
        self.proc.stdin.write(self.renderer.render().tobytes())

    def close(self):
        self.proc.stdin.close()
        status = self.proc.wait()
        self.renderer.close()
        if status:
            raise RuntimeError(f"ffmpeg exited with code {status}")


def _overlay_points(scene, env, points, mask):
    import mujoco

    samples = points[mask].cpu().numpy()
    transform = env.data.xmat[env.base].reshape(3, 3)
    xyz = samples[:, :3] @ transform.T + env.data.xpos[env.base]
    scene.ngeom = min(len(samples), scene.maxgeom)
    for i in range(scene.ngeom):
        color = (
            (0.92, 0.44, 0.06, 1.0) if samples[i, 4] == 0 else (0.08, 0.59, 0.79, 1.0)
        )
        mujoco.mjv_initGeom(
            scene.geoms[i],
            mujoco.mjtGeom.mjGEOM_SPHERE,
            np.full(3, 0.009),
            xyz[i],
            np.eye(3).ravel(),
            np.array(color, "f"),
        )


@torch.inference_mode()
def trial(
    actor,
    env,
    seed,
    mode="both",
    device="cpu",
    voxel_size=0.04,
    donor=None,
    video=None,
    viewer=None,
    keys=None,
):
    rng = np.random.default_rng(seed)
    offset, yaw = rng.uniform(-0.15, 0.15), rng.uniform(-math.pi / 18, math.pi / 18)
    record = env.reset(seed=seed, lateral=offset, yaw=yaw)
    if donor is not None:
        donor.reset(seed=seed + 1, lateral=-offset, yaw=-yaw)
    stream, history = ScanStream(device=device, voxel_size=voxel_size), None
    tick, errors, points_sum, legs = 0, 0.0, 0, 0
    begin = time.monotonic()
    while record["outcome"] == "active":
        if keys is not None and not env.stopping:
            while True:
                try:
                    key = keys.get_nowait()
                except Empty:
                    break
                if key in (ord("W"), ord("S")):
                    env.command[0] = np.clip(
                        env.command[0] + (0.1 if key == ord("W") else -0.1), -0.5, 1.0
                    )
                if key in (ord("A"), ord("D")):
                    env.command[2] = np.clip(
                        env.command[2] + (0.15 if key == ord("A") else -0.15), -1.0, 1.0
                    )
                if key == 32:
                    env.command.fill(0.0)
            record["command"] = env.command.copy()
        src = donor if mode == "shuffled" else env
        frame = stream.step(tick, src.raycast)
        valid = frame.valid
        if mode == "empty":
            valid = torch.zeros_like(valid)
        elif mode in ("no_front", "no_rear"):
            valid = valid & (frame.points[:, 4] == int(mode == "no_front"))
        obs = torch.as_tensor(record["obs"], device=device).view(1, 1, 42)
        history = (
            obs.expand(-1, 10, -1)
            if history is None
            else torch.cat((history[:, 1:], obs), 1)
        )
        command = torch.as_tensor(record["command"], device=device)[None]
        action = (
            actor(
                history,
                command,
                frame.points[None],
                valid[None],
                torch.tensor([frame.age], device=device),
            )[0]
            .cpu()
            .numpy()
        )
        previous_cmd = record["command"][0]
        record = env.step(action)
        if donor is not None:
            if donor.step(action)["outcome"] != "active":
                donor.reset(seed=seed + 1, lateral=-offset, yaw=-yaw)
        tick += 1
        legs += record["leg_collisions"]
        points_sum += int(valid.sum())
        errors += abs(float(record["state"][7]) - previous_cmd)
        if video is not None and tick % 2 == 0:
            video.write(env)
        if viewer is not None:
            if not viewer.is_running():
                raise KeyboardInterrupt("Playback window closed")
            with viewer.lock():
                viewer.cam.lookat[:] = record["state"][:3]
                _overlay_points(viewer.user_scn, env, frame.points, valid)
            viewer.sync()
            time.sleep(max(0.0, begin + tick * 0.02 - time.monotonic()))
    return dict(
        seed=int(seed),
        lateral_m=offset,
        yaw_deg=math.degrees(yaw),
        result=record["outcome"],
        failure_reason=record["failure_reason"],
        final_base_clearance_m=record["base_clearance"],
        final_shank_support_fraction=float(record["shank_support"]),
        time_s=tick * 0.02,
        progress_m=record["progress"],
        leg_collision_samples=legs,
        mean_valid_points=points_sum / tick,
        mean_abs_route_speed_error=float(errors / tick),
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", required=True, type=Path)
    parser.add_argument("--asset", type=Path)
    parser.add_argument(
        "--families", choices=FAMILIES, nargs="+", default=["stairs_up", "stairs_down"]
    )
    parser.add_argument("--modes", choices=MODES, nargs="+", default=["both"])
    parser.add_argument(
        "--cases", type=int, default=200, help="Independent cases per family and mode"
    )
    parser.add_argument("--level", choices=range(6), type=int, default=5)
    parser.add_argument("--flights", choices=[1, 2], type=int, default=2)
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--voxel-size", type=float, default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=["mujoco", "newton"], default="mujoco")
    parser.add_argument("--physics-device", default="cuda:0")
    parser.add_argument(
        "--video-dir",
        type=Path,
        help="Record a representative success and failure per evaluation group",
    )
    parser.add_argument(
        "--view", action="store_true", help="Show live reference-backend playback"
    )
    parser.add_argument(
        "--teleop",
        action="store_true",
        help="Use --view with W/S speed, A/D yaw, Space stop",
    )
    parser.add_argument("--visual-meshes", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("results/a2_evaluation.json")
    )
    a = parser.parse_args(argv)
    if a.cases < 1 or not math.isfinite(a.seconds) or a.seconds < 0.02:
        parser.error("Expected positive case count and at least one control step")
    if a.teleop and not a.view:
        parser.error("--teleop requires --view")
    torch.set_num_threads(1)
    from .export import load_policy

    actor = load_policy(a.ckpt, a.device)
    ckpt = torch.load(a.ckpt, map_location="cpu", weights_only=True)
    contract = ckpt.get("observation_contract", {})
    native_voxel = contract.get("voxel_size", 0.04)
    voxel = native_voxel if a.voxel_size is None else a.voxel_size
    if "perception" in contract:
        from .perception import observation_signature

        if contract["perception"] != observation_signature(native_voxel):
            raise ValueError(
                "Checkpoint and runner use different LiDAR observation contracts"
            )
    if voxel <= 0:
        parser.error("voxel size must be positive")
    if a.backend == "mujoco":
        from .environment import A2Env as Backend

        extra = {"visuals": a.visual_meshes}
    else:
        from .newton_env import NewtonA2Env as Backend

        extra = {"device": a.physics_device, "visuals": a.visual_meshes}
    report = dict(
        checkpoint=str(a.ckpt.resolve()),
        backend=a.backend,
        level=a.level,
        flights=a.flights,
        speed_m_s=0.35,
        hold_seconds=1.0,
        voxel_size=voxel,
        episode_seconds=a.seconds,
        trained_voxel_size=native_voxel,
        inference_voxel_override=voxel != native_voxel,
        manual_control=a.teleop,
        sensor_contract_verified=("perception" in contract),
        cases=[],
        groups={},
    )
    for family in a.families:
        for mode in a.modes:
            rows = []
            recorded = set()
            for i in range(a.cases):
                seed = FINAL_SEED + 100_000 * FAMILIES.index(family) + i
                env = Backend(
                    family,
                    a.level,
                    a.flights,
                    asset=a.asset,
                    seed=seed,
                    episode_steps=round(a.seconds / 0.02),
                    **extra,
                )
                from .environment import JOINTS

                if contract.get("joint_order", list(JOINTS)) != list(JOINTS):
                    raise ValueError("Joint ordering differs from the checkpoint")
                if (
                    i == 0
                    and "asset_sha256" in contract
                    and hashlib.sha256(env.asset.read_bytes()).hexdigest()
                    != contract["asset_sha256"]
                ):
                    raise ValueError("Robot asset differs from the checkpoint")
                donor = None
                if mode == "shuffled":
                    donor_family = (
                        "stairs_down" if family != "stairs_down" else "stairs_up"
                    )
                    donor = Backend(
                        donor_family,
                        a.level,
                        a.flights,
                        asset=a.asset,
                        seed=seed + 1,
                        **extra,
                    )
                with ExitStack() as stack:
                    for world in (env, donor):
                        if world is not None and hasattr(world, "close"):
                            stack.callback(world.close)
                    viewer = None
                    keys = SimpleQueue() if a.teleop else None
                    if a.view:
                        import mujoco.viewer

                        viewer = stack.enter_context(
                            mujoco.viewer.launch_passive(
                                env.model,
                                env.data,
                                key_callback=keys.put if keys is not None else None,
                            )
                        )
                    row = trial(
                        actor,
                        env,
                        seed,
                        mode,
                        a.device,
                        voxel,
                        donor,
                        viewer=viewer,
                        keys=keys,
                    )
                    category = "passed" if row["result"] == "passed" else "failed"
                    if a.video_dir and not a.teleop and category not in recorded:
                        path = a.video_dir / f"{family}_{mode}_{seed}_{category}.mp4"
                        video = Video(env, path)
                        stack.callback(video.close)
                        replay = trial(
                            actor, env, seed, mode, a.device, voxel, donor, video
                        )
                        row.update(
                            video=str(path), video_replay_outcome=replay["result"]
                        )
                        recorded.add(category)
                rows.append(row)
                report["cases"].append(dict(family=family, mode=mode, **row))
            outcomes = Counter(r["result"] for r in rows)
            passed = outcomes["passed"]
            final = (
                not a.teleop
                and family.startswith("stairs")
                and mode == "both"
                and a.level == 5
                and a.flights == 2
                and a.cases == 200
            )
            report["groups"][f"{family}/{mode}"] = dict(
                cases=a.cases,
                success_rate=passed / a.cases,
                wilson95=wilson(passed, a.cases),
                outcomes=dict(outcomes),
                target_passed=(passed >= 190 if final else None),
            )
            a.output.parent.mkdir(parents=True, exist_ok=True)
            part = a.output.with_suffix(a.output.suffix + ".tmp")
            part.write_text(json.dumps(report, indent=2, allow_nan=False))
            part.replace(a.output)
            print(f"{family}/{mode}: {passed}/{a.cases}", flush=True)


if __name__ == "__main__":
    main()
