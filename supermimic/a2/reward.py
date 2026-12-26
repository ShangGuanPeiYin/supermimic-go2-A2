"""A2 command-tracking reward. Public terms are weighted contributions per transition."""

from dataclasses import asdict, dataclass

import torch
from torch.nn import functional as F

from .geometry import leg_points


@dataclass(frozen=True)
class Reward:
    version: str = "a2-command-v3"
    dt: float = 0.02
    xy_threshold: float = 0.10
    yaw_threshold: float = 0.15
    tracking: float = 3.0
    yaw_drift: float = 0.25
    xy_drift: float = 0.50
    # Median base clearance at ticks 151..250 under zero joint offsets in the A2 MJCF.
    stand_height: float = 0.3314
    stand_height_width: float = 0.05
    stand_speed_width: float = 0.07
    stand_yaw_width: float = 0.22
    min_stand_feet: float = 3.0
    joint_limit: float = 2.0
    action_change: float = 0.005
    moving_action: float = 0.02
    standing_action: float = 0.35
    posture: float = 0.02
    standing_posture: float = 0.5
    height: float = 10.0
    tilt: float = 2.5
    roll_pitch: float = 0.05
    vertical_velocity: float = 2.0
    foot_edge: float = 0.25
    edge_margin: float = 0.035
    shank_collision: float = 0.20
    shank_radius: float = 0.035
    shank_sharpness: float = 80.0
    foot_slip: float = 0.10
    failure: float = 1.0


CFG = Reward()
EDGE_FAMILIES = ("stairs_up", "stairs_down", "step_up", "step_down", "boxes")


def contract():
    return {
        **asdict(CFG),
        "edge_families": list(EDGE_FAMILIES),
        "channel_score": "clamp(1-squared_error/squared_command,-1,1)",
        "heading_frame": "current base yaw",
        "stand_score": "3 * support_fraction * exp(-normalized_squared_speed_yaw_height_error)",
        "terminal_discount": "failure once; timeout bootstraps",
        "support_height_reference": "measured contacts on physical surfaces",
        "velocity_reference": "simulator heading-frame vx,vy and world wz",
    }


def command_terms(velocity, command):
    """Rate contributions for commanded motion and orthogonal drift, in heading frame."""
    xy = command[..., :2].square().sum(-1)
    yaw = command[..., 2].square()
    xy_on, yaw_on = xy >= CFG.xy_threshold**2, yaw >= CFG.yaw_threshold**2
    count = (xy_on.float() + yaw_on.float()).clamp_min(1.0)
    xy_error = (velocity[..., :2] - command[..., :2]).square().sum(-1)
    yaw_error = (velocity[..., 2] - command[..., 2]).square()
    return {
        "track_xy": CFG.tracking
        * xy_on
        / count
        * (1.0 - xy_error / xy.clamp_min(CFG.xy_threshold**2)).clamp(-1.0, 1.0),
        "track_yaw": CFG.tracking
        * yaw_on
        / count
        * (1.0 - yaw_error / yaw.clamp_min(CFG.yaw_threshold**2)).clamp(-1.0, 1.0),
        "yaw_drift": -CFG.yaw_drift * (xy_on & ~yaw_on) * velocity[..., 2].square(),
        "xy_drift": -CFG.xy_drift
        * (yaw_on & ~xy_on)
        * velocity[..., :2].square().sum(-1),
    }, ~(xy_on | yaw_on)


def action_cost(action, standing):
    weight = (
        CFG.moving_action + (CFG.standing_action - CFG.moving_action) * standing.float()
    )
    return weight * action.square().mean(-1)


def terms(
    mdp,
    old_state,
    state,
    command,
    action,
    previous,
    geo,
    support,
    contact,
    failure,
    *,
    edge_relevant,
):
    """The same per-step decomposition for real and imagined tensors, including failure once."""
    p, R, v, w, q, _ = state
    vel = mdp.velocity(state)
    rates, standing = command_terms(vel, command)
    height_error = p[..., 2] - support - CFG.stand_height
    stability = (
        vel[..., :2].square().sum(-1) / CFG.stand_speed_width**2
        + vel[..., 2].square() / CFG.stand_yaw_width**2
        + height_error.square() / CFG.stand_height_width**2
    )
    foot = geo[..., :12].reshape(*geo.shape[:-1], 4, 3)
    shank = geo[..., 12:].reshape_as(foot)
    foot_delta = leg_points(state)[0] - leg_points(old_state)[0]
    slip = (foot_delta[..., :2] / CFG.dt).square().sum(-1)
    edge = (CFG.edge_margin - foot[..., 1]).clamp(0.0, 0.10) / CFG.edge_margin
    collision = (
        F.softplus((CFG.shank_radius - shank[..., 0]) * CFG.shank_sharpness) / 4.0
    )
    body_w = (R.transpose(-1, -2) @ w.unsqueeze(-1)).squeeze(-1)
    rates.update(
        {
            "stand": CFG.tracking
            * standing
            * (contact.sum(-1) / CFG.min_stand_feet).clamp(0, 1)
            * (-stability).exp(),
            "height": -CFG.height * height_error.square(),
            "tilt": -CFG.tilt * R[..., 2, :2].square().sum(-1),
            "roll_pitch_rate": -CFG.roll_pitch * body_w[..., :2].square().sum(-1),
            "vertical_speed": -CFG.vertical_velocity * v[..., 2].square(),
            "action_change": -CFG.action_change * (action - previous).square().sum(-1),
            "action_magnitude": -action_cost(action, standing),
            "joint_limit": -CFG.joint_limit
            * (torch.relu(q - mdp.soft_hi) + torch.relu(mdp.soft_lo - q)).sum(-1),
            "posture": -(CFG.posture + CFG.standing_posture * standing)
            * (q - mdp.default_q).square().sum(-1),
            "foot_edge": -CFG.foot_edge * edge_relevant * (edge * contact).mean(-1),
            "shank_collision": -CFG.shank_collision * collision.mean(-1),
            "foot_slip": -CFG.foot_slip * (slip * contact).mean(-1),
        }
    )
    return {
        **{key: rate * CFG.dt for key, rate in rates.items()},
        "failure": -CFG.failure * failure.float(),
    }
