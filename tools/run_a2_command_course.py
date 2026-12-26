"""Start a fresh A2 command-v3 run; start its matched voxel comparison after main exit."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path


def available_gpu(index=None):
    fields = "index,uuid,memory.free,memory.total"
    output = subprocess.check_output(
        ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
        text=True,
    )
    candidates = []
    for row in output.splitlines():
        idx, uuid, free, total = [x.strip() for x in row.split(",")]
        if (index is None or int(idx) == index) and int(free) >= 0.2 * int(total):
            candidates.append(
                {
                    "physical_index": int(idx),
                    "uuid": uuid,
                    "free_mib": int(free),
                    "total_mib": int(total),
                }
            )
    if not candidates:
        raise RuntimeError("No requested GPU currently has 20 percent free memory")
    return max(candidates, key=lambda gpu: gpu["free_mib"])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir", type=Path, default=Path("logs/a2_course_command_v3_s41")
    )
    parser.add_argument(
        "--comparison-dir", type=Path, default=Path("logs/a2_voxel_pair_command_v3_s41")
    )
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cuda:0")
    parser.add_argument(
        "--physical-gpu",
        type=int,
        help="optional nvidia-smi index; otherwise choose greatest available memory",
    )
    parser.add_argument("--backend", choices=("mujoco", "newton"), default="mujoco")
    a = parser.parse_args(argv)
    a.run_dir.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, MUJOCO_GL="egl", PYTHONUNBUFFERED="1", OMP_NUM_THREADS="2")
    with ExitStack() as stack:
        lock = stack.enter_context((a.run_dir / "campaign.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for directory in (a.run_dir, a.comparison_dir):
            if any(
                (directory / name).exists()
                for name in ("args.json", "last.pt", "status.json", "train.jsonl")
            ):
                raise ValueError(f"Expected a fresh run directory: {directory}")
        gpu = None
        if a.device != "cpu":
            gpu = available_gpu(a.physical_gpu)
            env.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=gpu["uuid"])
        train = [
            sys.executable,
            "-u",
            "-m",
            "supermimic.a2.train",
            "--backend",
            a.backend,
            "--device",
            a.device,
            "--num-envs",
            "512",
            "--batch",
            "64",
            "--buffer-steps",
            "128",
            "--warmup",
            "32",
            "--wm-window",
            "5",
            "--wm-only-iters",
            "100",
            "--collect-steps",
            "3",
            "--ckpt-every",
            "100",
            "--eval-every",
            "500",
            "--iterations",
            "50000",
            "--seed",
            "41",
            "--voxel-size",
            ".04",
            "--run-dir",
            str(a.run_dir),
        ]
        console = stack.enter_context((a.run_dir / "console.log").open("ab"))
        from supermimic.a2.voxel_comparison import write_json

        with subprocess.Popen(
            train, env=env, stdout=console, stderr=subprocess.STDOUT
        ) as proc:
            write_json(
                a.run_dir / "launch.json",
                {
                    "orchestrator_pid": os.getpid(),
                    "trainer_pid": proc.pid,
                    "gpu": gpu,
                    "local_device": a.device,
                    "command": train,
                },
            )
            status = proc.wait()
            if status:
                raise subprocess.CalledProcessError(status, train)
        terminal = json.loads((a.run_dir / "status.json").read_text())
        a.comparison_dir.mkdir(parents=True, exist_ok=True)
        comparison_log = stack.enter_context(
            (a.comparison_dir / "console.log").open("ab")
        )
        print(
            f"Main trainer exited at {terminal['status']}; checking eligibility for 10 cm.",
            flush=True,
        )
        subprocess.run(
            [
                sys.executable,
                "-u",
                "-m",
                "supermimic.a2.voxel_comparison",
                "--main-run",
                str(a.run_dir),
                "--output",
                str(a.comparison_dir),
            ],
            env=env,
            stdout=comparison_log,
            stderr=subprocess.STDOUT,
            check=True,
        )


if __name__ == "__main__":
    main()
