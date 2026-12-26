"""Draw flat-terrain commands spanning all S0 promotion cases in physical units."""

VERSION = "a2-flat-commands-v3"
STAND, SINGLE, MIXED = 0.15, 0.60, 0.25
AXES = (
    (0, 0.20, 1.0),
    (0, -0.50, -0.20),
    (1, 0.18, 0.40),
    (1, -0.40, -0.18),
    (2, 0.35, 1.0),
    (2, -1.0, -0.35),
)


def contract():
    return dict(
        version=VERSION,
        standing_fraction=STAND,
        single_axis_fraction=SINGLE,
        mixed_fraction=MIXED,
        single_axes=[list(axis) for axis in AXES],
        mixed_axes="one signed vx, vy and yaw, signs independently balanced",
        non_flat_command=[0.35, 0.0, 0.0],
        lifetime="episode; stop at route completion",
    )


def draw(rng):
    category = rng.random()
    cmd = [0.0, 0.0, 0.0]
    if category < STAND:
        return cmd
    if category < STAND + SINGLE:
        axis, lo, hi = rng.choice(AXES)
        cmd[axis] = rng.uniform(lo, hi)
    else:
        for i in range(3):
            _, lo, hi = AXES[2 * i + rng.randrange(2)]
            cmd[i] = rng.uniform(lo, hi)
    return cmd
