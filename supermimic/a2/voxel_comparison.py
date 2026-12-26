"""Sequential equal-data-budget 4 cm / 10 cm training and paired staircase evaluation."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def write_json(path, value):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def matched_options(cfg, iteration, sim_steps, directory):
    options = {
        **cfg,
        "run_dir": directory,
        "iterations": iteration,
        "voxel_size": 0.10,
        "match_budget": True,
    }
    # Physical warmup/refills are actual data and count towards both budgets.
    warmup, remainder = divmod(sim_steps, cfg["num_envs"])
    warmup -= cfg["collect_steps"] * iteration
    if remainder or warmup < cfg["wm_window"]:
        raise ValueError(
            "Recorded transitions cannot match a fixed number of environments and updates"
        )
    options["warmup"] = warmup
    command = []
    for key, value in options.items():
        if key == "resume" or value is None or value is False:
            continue
        command.append("--" + key.replace("_", "-"))
        if value is not True:
            command.append(str(value))
    return command


def paired_report(base, other):
    def index(report):
        return {
            (r["family"], r["seed"]): r["result"] == "passed"
            for r in report["cases"]
            if r["mode"] == "both"
        }

    left, right = index(base), index(other)
    if left.keys() != right.keys():
        raise ValueError("Case identifiers differ")
    result = {}
    for family in ("stairs_up", "stairs_down"):
        keys = [k for k in left if k[0] == family]
        if len(keys) != 200:
            raise ValueError("Expected 200 holdout cases per direction")
        both = sum(left[k] and right[k] for k in keys)
        only4 = sum(left[k] and not right[k] for k in keys)
        only10 = sum(right[k] and not left[k] for k in keys)
        result[family] = {
            "cases": len(keys),
            "both_pass": both,
            "only_4cm": only4,
            "only_10cm": only10,
            "both_fail": len(keys) - both - only4 - only10,
            "rate_4cm": (both + only4) / len(keys),
            "rate_10cm": (both + only10) / len(keys),
            "paired_delta": (only4 - only10) / len(keys),
        }
    return result


def eligible_main(checkpoint):
    """Only a v3 4 cm main run that advanced out of S0 qualifies."""
    if checkpoint.get("reward_version") != "a2-command-v3":
        raise ValueError("Matched comparison requires the command-v3 reward")
    if checkpoint["args"]["voxel_size"] != 0.04:
        raise ValueError("The main policy must have 4 cm voxels")
    return checkpoint["curriculum"]["stage"] >= 1


def run(main_dir, out):
    status = out / "status.json"
    terminal = (
        "accepted",
        "final_threshold_missed",
        "iteration_limit_without_final_acceptance",
    )
    write_json(
        status, {"status": "waiting_for_4cm", "pid": os.getpid(), "main": str(main_dir)}
    )
    while True:
        p = main_dir / "status.json"
        if p.exists():
            try:
                state = json.loads(p.read_text())["status"]
            except (json.JSONDecodeError, FileNotFoundError):
                # Also accept checkpoints from an older trainer writing status in place.
                time.sleep(0.2)
                continue
            if state == "paused_s0_zero":
                write_json(
                    status,
                    {"status": "ineligible_4cm_paused_s0", "main": str(main_dir)},
                )
                return
            if state in terminal:
                break
            if state == "final_evaluation_error":
                raise RuntimeError("Main run's final evaluation failed")
        pid = json.loads((main_dir / "process.json").read_text())["pid"]
        if not Path(f"/proc/{pid}").exists():
            raise RuntimeError(
                "Main run stopped without a terminal status; resume it and restart comparison"
            )
        time.sleep(30)
    import torch

    main = torch.load(main_dir / "last.pt", map_location="cpu", weights_only=True)
    if not eligible_main(main):
        write_json(
            status,
            {
                "status": "ineligible_4cm_did_not_pass_s0",
                "iteration": main["iteration"],
                "main": str(main_dir),
            },
        )
        return
    cfg = main["args"]
    target = out / "train_10cm"
    write_json(
        status,
        {
            "status": "training_10cm",
            "iteration_budget": main["iteration"],
            "transition_budget": main["sim_steps"],
            "target": str(target),
        },
    )
    options = matched_options(cfg, main["iteration"], main["sim_steps"], target)
    if not (target / "status.json").exists():
        if (target / "last.pt").exists():
            raise RuntimeError(
                "Interrupted comparison run. Restart from a fresh comparison directory for exact data accounting"
            )
        subprocess.run(
            [sys.executable, "-m", "supermimic.a2.train", *options], check=True
        )
    baseline = json.loads((target / "status.json").read_text())
    if baseline["status"] == "paused_s0_zero":
        write_json(
            status,
            {
                "status": "paused_10cm_zero_s0",
                "iteration": baseline["iteration"],
                "target": str(target),
                "eligible_for_stair_comparison": False,
            },
        )
        return
    if baseline["status"] != "budget_matched":
        raise ValueError("10 cm run lacks terminal budget_matched status")
    other = torch.load(target / "last.pt", map_location="cpu", weights_only=True)
    if (
        other["iteration"],
        other["sim_steps"],
        other["args"]["seed"],
        other["args"]["voxel_size"],
    ) != (main["iteration"], main["sim_steps"], cfg["seed"], 0.10):
        raise ValueError(
            "Comparison seed, data budget, update budget or voxel size mismatch"
        )
    reports = []
    write_json(status, {"status": "paired_evaluation", "cases_per_direction": 200})
    for label, directory in (("4cm", main_dir), ("10cm", target)):
        path = directory / "final" / "stairs.json"
        if not path.exists():
            path = out / (label + "_stairs.json")
            cmd = [
                sys.executable,
                "-m",
                "supermimic.a2.evaluate",
                "--ckpt",
                str(directory / "last.pt"),
                "--device",
                cfg["device"],
                "--backend",
                cfg["backend"],
                "--physics-device",
                cfg["device"],
                "--cases",
                "200",
                "--output",
                str(path),
            ]
            if cfg.get("asset"):
                cmd += ["--asset", str(cfg["asset"])]
            subprocess.run(cmd, check=True)
        reports.append(json.loads(path.read_text()))
    write_json(
        out / "paired_success.json",
        {
            "seed": cfg["seed"],
            "sim_steps": main["sim_steps"],
            "iterations": main["iteration"],
            "paired": paired_report(*reports),
        },
    )
    write_json(status, {"status": "completed", "report": "paired_success.json"})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--main-run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "runner.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run(args.main_run, args.output)
        except Exception as exc:
            write_json(
                args.output / "status.json", {"status": "error", "error": str(exc)}
            )
            raise


if __name__ == "__main__":
    main()
