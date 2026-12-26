"""Render the actor's visible A2 point slots from a recorded scan NPZ."""

import argparse
from pathlib import Path

import numpy as np


def render_scan(points, valid, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xyz = points[valid]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for ax, second, name in zip(axes, (2, 1), ("Height z", "Left y")):
        for sensor, label in ((0, "front LiDAR"), (1, "rear LiDAR")):
            selected = xyz[xyz[:, 4] == sensor]
            ax.scatter(selected[:, 0], selected[:, second], s=8, alpha=.8, label=label)
        ax.set(xlabel="Forward x (m)", ylabel=name + " (m)", aspect="equal", xlim=(-1.2, 1.2))
        ax.grid(alpha=.2)
    axes[0].legend()
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scan", type=Path, help="NPZ with points [350,5] and valid [350]")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with np.load(args.scan) as scan:
        render_scan(scan["points"], scan["valid"].astype(bool), args.output)


if __name__ == "__main__":
    main()
