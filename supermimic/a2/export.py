"""Export a trained A2 actor as a standalone CPU TorchScript policy."""

import argparse
import copy
import json
from pathlib import Path

import torch

from .policy import A2Policy
from .perception import observation_signature


def export_policy(actor, output, observation_contract=None):
    actor = copy.deepcopy(actor).cpu().eval()
    model = torch.jit.script(actor)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    contract = observation_contract or {"perception": observation_signature()}
    torch.jit.save(model, str(output), _extra_files={"a2_contract.json": json.dumps(contract)})


def _read_actor(ckpt, device):
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=True)
    if checkpoint.get("format") != "supermimic-a2-v1":
        raise ValueError("expected an A2 SuperMimic checkpoint")
    contract = checkpoint.get("observation_contract", {}).get("perception", {})
    if contract != observation_signature(contract.get("voxel_size", 0.04)):
        raise ValueError("checkpoint LiDAR observation contract does not match this implementation")
    actor = A2Policy()
    actor.load_state_dict(checkpoint["pi"], strict=True)
    return actor.to(device).eval(), checkpoint["observation_contract"]


def load_policy(ckpt, device="cpu"):
    return _read_actor(ckpt, device)[0]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    actor, contract = _read_actor(args.ckpt, "cpu")
    export_policy(actor, args.output, contract)
    print(args.output)


if __name__ == "__main__":
    main()
