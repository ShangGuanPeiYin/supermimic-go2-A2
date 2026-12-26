"""Run the frozen final A2 suite once, after disjoint promotion gates have passed."""

import json
import os
import subprocess
import sys

from .curriculum import BASIC


def acceptance_status(stairs, regressions):
    paired = [stairs.get(f"{name}/both", {}) for name in ("stairs_up", "stairs_down")]
    stair_ok = all(
        group.get("cases") == 200 and group.get("target_passed") is True
        for group in paired
    )
    basic = [regressions.get(f"{name}/both", {}) for name in BASIC]
    base_ok = all(
        group.get("cases") == 100 and group.get("success_rate", 0.0) >= 0.85
        for group in basic
    )
    return {
        "status": "accepted" if stair_ok and base_ok else "final_threshold_missed",
        "stair_threshold_passed": stair_ok,
        "basic_regression_passed": base_ok,
    }


def final_evaluation(checkpoint, args):
    out = args.run_dir / "final"
    out.mkdir(exist_ok=True)
    base = [
        sys.executable,
        "-m",
        "supermimic.a2.evaluate",
        "--ckpt",
        str(checkpoint),
        "--backend",
        args.backend,
        "--device",
        args.device,
        "--physics-device",
        args.device,
    ]
    if args.asset:
        base.extend(["--asset", str(args.asset)])
    tests = [
        (
            "stairs",
            [
                "--cases",
                "200",
                "--families",
                "stairs_up",
                "stairs_down",
                "--modes",
                "both",
            ],
        ),
        (
            "regression",
            [
                "--cases",
                "100",
                "--level",
                "0",
                "--flights",
                "1",
                "--families",
                "flat",
                "ramp_up",
                "ramp_down",
                "bumps",
                "step_up",
                "step_down",
                "boxes",
            ],
        ),
        (
            "ablations",
            [
                "--cases",
                "200",
                "--families",
                "stairs_up",
                "stairs_down",
                "--modes",
                "no_front",
                "no_rear",
                "empty",
                "shuffled",
            ],
        ),
    ]
    results = {}
    env = {**os.environ, "MUJOCO_GL": os.environ.get("MUJOCO_GL", "egl")}
    for name, options in tests:
        path = out / f"{name}.json"
        if name == "stairs" and args.backend == "mujoco":
            options += ["--video-dir", str(out / "videos")]
        subprocess.run(base + options + ["--output", str(path)], check=True, env=env)
        results[name] = json.loads(path.read_text())["groups"]
    return dict(
        acceptance_status(results["stairs"], results["regression"]),
        checkpoint=str(checkpoint),
        reports=str(out),
    )
