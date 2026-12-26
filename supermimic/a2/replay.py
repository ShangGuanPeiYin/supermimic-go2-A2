"""Episode-safe replay with one copy of each published scan per environment."""

import torch

from supermimic.go2.buffer import ReplayBuffer


class A2Replay(ReplayBuffer):
    def __init__(self, steps, num_envs, device):
        super().__init__(steps, num_envs, device)
        self.terrain_course = True
        shape = (steps, num_envs)
        for key in ("terrain_id", "episode_id", "packet_id"):
            self.data[key] = torch.zeros(shape, dtype=torch.long, device=device)
        self.data["timeout"] = torch.zeros(shape, dtype=torch.bool, device=device)
        self.data["command1"] = torch.zeros((*shape, 3), device=device)
        for key in ("packet_age", "support", "support1"):
            self.data[key] = torch.zeros(shape, device=device)
        for key, dtype in (
            ("contacts1", torch.bool),
            ("clearance", torch.float32),
            ("clearance_valid", torch.bool),
        ):
            self.data[key] = torch.zeros((*shape, 4), dtype=dtype, device=device)
        self.row_keys = [None] * steps
        self.packets = {}

    def add(self, transition, frames):
        keys = [
            (env, frame.episode_id, frame.packet_id) for env, frame in enumerate(frames)
        ]
        # Add references first: the oldest row may refer to the still-live scan.
        for key, frame in zip(keys, frames, strict=True):
            if key not in self.packets:
                self.packets[key] = [
                    frame.points.detach().clone(),
                    frame.valid.detach().clone(),
                    0,
                ]
            self.packets[key][2] += 1
        if self.row_keys[self.ptr] is not None:
            for key in self.row_keys[self.ptr]:
                packet = self.packets[key]
                packet[2] -= 1
                if not packet[2]:
                    del self.packets[key]
        self.row_keys[self.ptr] = keys
        super().add(transition)

    def starts(self, ages, envs, hist=10, max_horizon=5):
        rows = self._row(ages)
        result = {key: values[rows, envs] for key, values in self.data.items()}
        back = torch.arange(hist - 1, -1, -1, device=self.device)
        back = torch.minimum(back, torch.minimum(ages, result["ep_step"])[:, None])
        result["history"] = self.data["obs"][
            self._row(ages[:, None] - back), envs[:, None]
        ]
        keys = [
            self.row_keys[r][e]
            for r, e in zip(rows.tolist(), envs.tolist(), strict=True)
        ]
        for i, name in enumerate(("points", "valid")):
            result[name] = torch.stack([self.packets[key][i] for key in keys]).to(
                self.device
            )
        # A launch after a reset or sensor refresh can never reuse the earlier packet.
        offsets = torch.arange(max_horizon, device=self.device)
        future_ages = ages[:, None] + offsets
        idx = self._row(future_ages.clamp_max(self.size - 1))
        continuous = (
            (future_ages < self.size)
            & (
                self.data["episode_id"][idx, envs[:, None]]
                == result["episode_id"][:, None]
            )
            & (
                self.data["packet_id"][idx, envs[:, None]]
                == result["packet_id"][:, None]
            )
        )
        result["horizon"] = continuous.long().cumprod(1).sum(1)
        return result

    def value_windows(self, ages, envs, horizon):
        """Observed reward prefixes with the actual last pre-reset state as bootstrap."""
        offsets = torch.arange(horizon, device=self.device)
        times = ages[:, None] + offsets
        rows = self._row(times.clamp_max(self.size - 1))
        env_col = envs[:, None]
        first = rows[:, 0]
        same_episode = (
            self.data["episode_id"][rows, env_col]
            == self.data["episode_id"][first, envs, None]
        )
        done = self.data["done"][rows, env_col]
        alive = torch.cat((torch.ones_like(done[:, :1]), ~done[:, :-1]), 1)
        valid = ((times < self.size) & same_episode & alive).long().cumprod(1).bool()
        length = valid.sum(1)
        last = rows.gather(1, (length - 1)[:, None]).squeeze(1)
        start = {
            key: self.data[key][first, envs]
            for key in (
                "s",
                "a_prev",
                "command",
                "remaining",
                "xi",
                "terrain_id",
                "support",
            )
        }
        end = {
            key: self.data[key][last, envs]
            for key in (
                "s1",
                "a",
                "command1",
                "remaining",
                "xi",
                "terrain_id",
                "support1",
                "done",
                "timeout",
            )
        }
        rewards = self.data["r"][rows, env_col].masked_fill(~valid, 0.0)
        return start, end, rewards, length

    def sample_value(self, batch, horizon):
        # 75% of seeds have enough chronological history ahead once the ring fills.
        # The rest are uniform over all retained rows, keeping even the newest row eligible.
        mature = 3 * batch // 4 if self.size >= horizon else 0
        ages = torch.cat(
            (
                torch.randint(
                    max(1, self.size - horizon + 1), (mature,), device=self.device
                ),
                torch.randint(self.size, (batch - mature,), device=self.device),
            )
        )
        envs = torch.randint(self.num_envs, (batch,), device=self.device)
        return self.value_windows(ages, envs, horizon)

    def sample_policy(self, batch):
        return self.starts(
            torch.randint(self.size, (batch,), device=self.device),
            torch.randint(self.num_envs, (batch,), device=self.device),
        )
