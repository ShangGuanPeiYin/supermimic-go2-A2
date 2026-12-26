"""SuperMimic updates on scan-bounded trajectories with privileged A2 slab geometry."""

import torch
from torch.nn import functional as F

from supermimic.go2.config import CONTROL_DT, CommandCfg, NetworkCfg
from supermimic.go2.learner import Learner, requires_grad
from supermimic.go2.mdp import normalize_xi, unflatten_state
from supermimic.go2.networks import Critic, WorldModel

from . import reward as command_reward
from .geometry import FOOT_RADIUS
from .policy import A2Policy


def scan_returns(rewards, deaths, values, gamma, lam):
    """Unpadded, time-major trajectories. Bootstrap once, at their scan boundary."""
    survival = (1 - deaths).cumprod(0)
    before = torch.cat((torch.ones_like(survival[:1]), survival[:-1]), 0)
    discounts = gamma ** torch.arange(len(rewards), device=rewards.device)
    total = (discounts[:, None] * before * rewards).sum(0)
    total = total + gamma ** len(rewards) * survival[-1] * values[-1]
    with torch.no_grad():
        next_target = values[-1]
        targets = []
        for i in reversed(range(len(rewards))):
            next_target = rewards[i] + gamma * (1 - deaths[i]) * (
                (1 - lam) * values[i + 1] + lam * next_target
            )
            targets.append(next_target)
    return total, torch.stack(targets[::-1])


REAL_VALUE_HORIZON = 64
GAMMA = 0.99


def physical_return(rewards, length, done, timeout, next_value, gamma=GAMMA):
    discounts = gamma ** torch.arange(rewards.shape[1], device=rewards.device)
    observed = (rewards * discounts).sum(-1)
    bootstrap = gamma**length * next_value
    return observed + torch.where(~done | timeout, bootstrap, 0.0)


class A2Learner:
    # Same supervised delta/rotation/contact loss as the original SuperMimic learner.
    wm_update = Learner.wm_update

    def __init__(self, mdp, terrain, device, lr=2e-4, cfg=None):
        self.mdp, self.terrain = mdp, terrain
        self.cfg = cfg or NetworkCfg()
        self.commands = CommandCfg()
        self.pi = A2Policy().to(device)
        self.wm = WorldModel(self.cfg, 24).to(device)
        self.critic = Critic(self.cfg, 24).to(device)
        self.opt_wm = torch.optim.Adam(self.wm.parameters(), lr=lr)
        self.opt_pi = torch.optim.Adam(self.pi.parameters(), lr=lr, betas=(0.9, 0.95))
        self.opt_v = torch.optim.Adam(self.critic.parameters(), lr=lr)
        self.error_floor = torch.tensor(
            [0.003] * 3
            + [0.005] * 3
            + [0.02] * 3
            + [0.05] * 3
            + [0.003] * 12
            + [0.05] * 12,
            device=device,
        )

    def model_step(self, state, action, xi_normalized, tile):
        ground, support = self.terrain.query(state, tile)
        return self.wm.predict(state, action, xi_normalized, ground, support)

    @torch.no_grad()
    def observe(self, t):
        s, s1 = unflatten_state(t["s"]), unflatten_state(t["s1"])
        g, support = self.terrain.query(s, t["terrain_id"])
        self.wm.in_norm.update(
            self.wm.inputs(s, t["a"], normalize_xi(t["xi"]), g, support)
        )
        self.wm.out_norm.update(self.wm.targets(s, s1))

    def _critic_features(self, state, previous, t, geo, support):
        base = self.mdp.critic_features(
            state,
            previous,
            t["command"],
            t["remaining"],
            t["xi"],
            self.commands.max_steps,
            support,
        )
        return torch.cat((base, geo), -1)

    @torch.no_grad()
    def measured_values(self, replay, batch):
        start, end, rewards, length = replay.sample_value(batch, REAL_VALUE_HORIZON)
        state, following = unflatten_state(start["s"]), unflatten_state(end["s1"])
        geo, _ = self.terrain.query(state, start["terrain_id"])
        geo1, _ = self.terrain.query(following, end["terrain_id"])
        inputs = self._critic_features(
            state, start["a_prev"], start, geo, start["support"]
        )
        after = self._critic_features(
            following,
            end["a"],
            dict(end, command=end["command1"]),
            geo1,
            end["support1"],
        )
        target = physical_return(
            rewards, length, end["done"], end["timeout"], self.critic(after)
        )
        return inputs, target, length.float().mean()

    def prefit_value(self, replay, batch):
        """Fit value targets from physical trajectories before the first actor update."""
        inputs, target, value_steps = self.measured_values(replay, batch)
        self.critic.norm.update(inputs)
        loss = F.smooth_l1_loss(self.critic(inputs), target)
        self.opt_v.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), 1.0, error_if_nonfinite=True
        )
        self.opt_v.step()
        return {"real_v_loss": loss.detach(), "real_value_steps": value_steps}

    def _rollout(self, t, steps):
        state, history, previous = unflatten_state(t["s"]), t["history"], t["a_prev"]
        tokens = self.pi.encode_points(t["points"], t["valid"])
        geo, support = self.terrain.query(state, t["terrain_id"])
        stance_support = t["support"]
        critic_inputs = [self._critic_features(state, previous, t, geo, stance_support)]
        rewards, deaths = [], []
        totals = {}
        xi = normalize_xi(t["xi"])
        for i in range(steps):
            action = self.pi.act_encoded(
                history,
                t["command"],
                tokens,
                t["valid"],
                t["packet_age"] + i * CONTROL_DT,
            )
            new_state, logits = self.wm.predict(state, action, xi, geo, support)
            old_state = state
            state = new_state
            geo, support = self.terrain.query(state, t["terrain_id"])
            feet_z = self.terrain.feet_world(state)[..., 2] - FOOT_RADIUS
            on_ground = logits > 0
            low = feet_z.masked_fill(~on_ground, torch.inf).amin(-1)
            high = feet_z.masked_fill(~on_ground, -torch.inf).amax(-1)
            stance_support = torch.where(
                on_ground.any(-1), support.clamp(low, high), stance_support
            )
            death = self.mdp.soft_termination(state, stance_support)
            parts = command_reward.terms(
                self.mdp,
                old_state,
                state,
                t["command"],
                action,
                previous,
                geo,
                stance_support,
                logits.sigmoid(),
                death,
                edge_relevant=self.terrain.edge_mask(t["terrain_id"]),
            )
            reward = sum(parts.values())
            for key, val in parts.items():
                totals[key] = totals.get(key, 0.0) + val.detach().sum()
            rewards.append(reward)
            deaths.append(death)
            obs = self.mdp.add_noise(self.mdp.obs(state, action, t["xi"]))
            history = torch.cat((history[:, 1:], obs[:, None]), 1)
            previous = action
            critic_inputs.append(
                self._critic_features(state, previous, t, geo, stance_support)
            )
        critic_inputs = torch.stack(critic_inputs)
        values = self.critic(critic_inputs)
        objective, targets = scan_returns(
            torch.stack(rewards), torch.stack(deaths), values, 0.99, 0.95
        )
        return (
            objective,
            critic_inputs[:-1].detach().flatten(0, 1),
            targets.flatten(),
            totals,
        )

    def policy_update(self, replay, batch):
        sampled = replay.sample_policy(batch)
        features, targets, objectives = [], [], []
        batch_terms = {}
        requires_grad(self.wm, False)
        requires_grad(self.critic, False)
        try:
            for h in range(1, 6):
                ids = (sampled["horizon"] == h).nonzero().flatten()
                if ids.numel():
                    obj, x, y, term_sums = self._rollout(
                        {k: v[ids] for k, v in sampled.items()}, h
                    )
                    for key, val in term_sums.items():
                        batch_terms[key] = batch_terms.get(key, 0.0) + val
                    objectives.append(obj)
                    features.append(x)
                    targets.append(y)
            _, vel, height = self.pi.forward_aux(
                sampled["history"],
                sampled["command"],
                sampled["points"],
                sampled["valid"],
                sampled["packet_age"],
            )
            state = unflatten_state(sampled["s"])
            true_vel = (state[1].transpose(-1, -2) @ state[2].unsqueeze(-1)).squeeze(-1)
            mask = sampled["clearance_valid"]
            h_err = (height - sampled["clearance"]).square()
            aux = F.mse_loss(vel, true_vel) + (
                mask * h_err
            ).sum() / mask.sum().clamp_min(1)
            loss = -torch.cat(objectives).mean() + 0.1 * aux
            self.opt_pi.zero_grad(set_to_none=True)
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(
                self.pi.parameters(), 1.0, error_if_nonfinite=True
            )
            self.opt_pi.step()
        finally:
            requires_grad(self.wm, True)
            requires_grad(self.critic, True)
        features, targets = torch.cat(features), torch.cat(targets)
        self.critic.norm.update(features)
        measured, measured_targets, value_steps = self.measured_values(replay, batch)
        real_v_loss = F.mse_loss(self.critic(measured), measured_targets)
        value_loss = 0.5 * (F.mse_loss(self.critic(features), targets) + real_v_loss)
        self.opt_v.zero_grad(set_to_none=True)
        value_loss.backward()
        torch.nn.utils.clip_grad_norm_(
            self.critic.parameters(), 1.0, error_if_nonfinite=True
        )
        self.opt_v.step()
        mean_terms = {k: v / features.shape[0] for k, v in batch_terms.items()}
        return {
            "imagined_terms": mean_terms,
            "imagined_reward": sum(mean_terms.values()),
            "pi_loss": loss.detach(),
            "aux_loss": aux.detach(),
            "v_loss": value_loss.detach(),
            "real_v_loss": real_v_loss.detach(),
            "real_value_steps": value_steps,
            "pi_gradnorm": norm.detach(),
            "mean_horizon": sampled["horizon"].float().mean(),
        }

    def checkpoint(self):
        return {
            k: getattr(self, k).state_dict()
            for k in ("pi", "wm", "critic", "opt_pi", "opt_wm", "opt_v")
        }

    def restore(self, state):
        for k in ("pi", "wm", "critic", "opt_pi", "opt_wm", "opt_v"):
            getattr(self, k).load_state_dict(state[k])
