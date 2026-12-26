"""A2 point tokens and a proprioception-conditioned attention policy."""

import torch
from torch import nn
from torch.nn import functional as F


class LinearPointAttention(nn.Module):
    """Positive-kernel linear attention in O(points * width^2) memory/time."""

    def __init__(self, width=32):
        super().__init__()
        self.query = nn.Linear(width, width)
        self.key = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        self.norm = nn.LayerNorm(width)

    def forward(self, x, valid):
        q = F.elu(self.query(x)) + 1.0
        k = (F.elu(self.key(x)) + 1.0) * valid.unsqueeze(-1)
        kv = k.transpose(-2, -1) @ x
        normalizer = (q * k.sum(dim=-2, keepdim=True)).sum(-1, keepdim=True).clamp_min(1e-6)
        context = (q @ kv) / normalizer
        return self.norm(x + self.output(context)) * valid.unsqueeze(-1)


def _projection(input_width, output_width):
    return nn.Sequential(nn.Linear(input_width, output_width), nn.LayerNorm(output_width), nn.SiLU())


class A2Policy(nn.Module):
    """Actor consumes history [B,10,42], command, points [B,350,5], mask, age in s."""

    def __init__(self, action_clip=3.0):
        super().__init__()
        self.action_clip = float(action_clip)
        self.embed = nn.Linear(5, 32)
        self.encoder = nn.ModuleList([LinearPointAttention(), LinearPointAttention()])
        obs_scale = torch.ones(42)
        obs_scale[12:24] = 0.1   # angular velocity of individual joints
        obs_scale[24:27] = 0.25  # base angular velocity
        self.register_buffer("obs_scale", obs_scale)
        self.history_net = nn.Sequential(_projection(10 * 42 + 4, 512), _projection(512, 512))
        self.cross_query = nn.Linear(512, 16 * 32)
        # Each head projects a 32-D proprioceptive query over shared 32-D point tokens.
        self.cross_key = nn.Linear(32, 32)
        self.cross_value = nn.Linear(32, 32)
        self.fusion = nn.Sequential(_projection(1024, 512), _projection(512, 512))
        self.action = nn.Linear(512, 12)
        self.velocity = nn.Linear(512, 3)
        self.clearance = nn.Linear(512, 4)
        with torch.no_grad():
            self.action.weight.mul_(0.01)
            self.action.bias.zero_()

    def encode_points(self, points, valid):
        # Shield all dependent matrix products against NaNs in padded sensor slots.
        clean = torch.where(valid.unsqueeze(-1), points, torch.zeros_like(points))
        x = self.embed(clean) * valid.unsqueeze(-1)
        for layer in self.encoder:
            x = layer(x, valid)
        return x

    def _features(self, history, command, tokens, valid, packet_age):
        age = packet_age.reshape(-1, 1).clamp(min=0.0, max=2.0)
        obs = (history * self.obs_scale).flatten(1)
        state = self.history_net(torch.cat((obs, command, age), dim=-1))
        query = self.cross_query(state).reshape(-1, 16, 32)
        logits = query @ self.cross_key(tokens).transpose(-2, -1) * (32.0 ** -0.5)
        mask = valid.unsqueeze(1)
        # Explicit renormalization maps a completely missing scan to zero context.
        weights = torch.softmax(logits.masked_fill(~mask, -10000.0), dim=-1) * mask
        weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        terrain = (weights @ self.cross_value(tokens)).flatten(1)
        return self.fusion(torch.cat((state, terrain), dim=-1))

    def _action(self, features):
        return self.action_clip * torch.tanh(self.action(features) / self.action_clip)

    def act_encoded(self, history, command, tokens, valid, packet_age):
        return self._action(self._features(history, command, tokens, valid, packet_age))

    def forward_aux(self, history, command, points, valid, packet_age):
        tokens = self.encode_points(points, valid)
        features = self._features(history, command, tokens, valid, packet_age)
        return self._action(features), self.velocity(features), self.clearance(features)

    def forward(self, history, command, points, valid, packet_age):
        return self.act_encoded(history, command, self.encode_points(points, valid), valid, packet_age)
