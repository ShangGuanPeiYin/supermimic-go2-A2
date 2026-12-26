"""Capture open-stair geometry and A2 policy inputs at repeatable diagnostic poses."""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np

from supermimic.a2.environment import A2Env
from supermimic.a2.perception import ScanStream, lidar_rays
from tools.view_a2_scan import render_scan


def on_box(points, box):
    extents = np.abs(points - box[:3]) - box[3:]
    # A voxel centroid can sit slightly inside a box when two adjacent faces contribute.
    return (extents.max(-1) <= 0.005) & (extents.max(-1) >= -0.02)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--asset", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/a2_geometry"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axes = plt.subplots(2, 1, figsize=(9, 6), layout="constrained")
    report = []
    for family, ax in zip(("stairs_up", "stairs_down"), axes):
        env = A2Env(family, 5, 2, asset=args.asset)
        g = env.geometry
        for name, box in zip(g.names, g.boxes):
            cx, _, cz, hx, _, hz = box
            ax.add_patch(Rectangle((cx - hx, cz - hz), 2 * hx, 2 * hz, color="#426782"))
        ax.set(
            xlim=(-0.5, g.length),
            ylim=(-0.2, 2.6),
            aspect="equal",
            xlabel="Route progress (m)",
            ylabel="Height (m)",
            title=family,
        )
        for label, x, support, target in [
            ("approach", 0.50, g.start_z, "run1_step1"),
            (
                "landing",
                g.mid_x,
                g.boxes[g.names.index("middle"), 2] + 0.0125,
                "run2_step1",
            ),
            (
                "second_flight",
                g.boxes[g.names.index("run2_step1"), 0],
                g.boxes[g.names.index("run2_step1"), 2] + 0.0125,
                "run2_step2",
            ),
        ]:
            env.data.qpos[:3] = [x, 0, support + env.target_height]
            mujoco.mj_forward(env.model, env.data)
            box = g.boxes[g.names.index(target)]
            stream = ScanStream()
            raw = np.zeros(2, dtype=int)
            for tick in range(5):
                origins, dirs, ids = lidar_rays(tick)
                hit, valid = env.raycast(origins.numpy(), dirs.numpy())
                raw += np.bincount(
                    ids.numpy()[valid & on_box(hit + env.data.qpos[:3], box)],
                    minlength=2,
                )
                frame = stream.step(tick, env.raycast)
            points, valid = frame.points.numpy(), frame.valid.numpy()
            names = points[:, 4].astype(int)
            target_mask = valid & on_box(points[:, :3] + env.data.qpos[:3], box)
            sampled = np.bincount(names[target_mask], minlength=2)
            stem = f"{family}_{label}"
            np.savez(args.output / (stem + ".npz"), points=points, valid=valid)
            render_scan(points, valid, args.output / (stem + ".png"))
            report.append(
                dict(
                    family=family,
                    pose=label,
                    base_xyz=env.data.qpos[:3].tolist(),
                    target_tread=target,
                    ray_hits_front_rear=raw.tolist(),
                    retained_target_front_rear=sampled.tolist(),
                    valid_points=int(valid.sum()),
                )
            )
    fig.savefig(args.output / "course.png", dpi=140)
    plt.close(fig)
    (args.output / "visibility.json").write_text(json.dumps(report, indent=2))
    for row in report:
        print(
            row["family"],
            row["pose"],
            row["ray_hits_front_rear"],
            row["retained_target_front_rear"],
        )


if __name__ == "__main__":
    main()
