"""Install the pinned Unitree A2 collision MJCF from an upstream checkout or URL."""

import argparse
import hashlib
from pathlib import Path
import shutil
from urllib.request import urlopen

REVISION = "4a734a83c8fd00727e2fb4764c6febc126145d40"
SOURCE = (
    "https://raw.githubusercontent.com/unitreerobotics/unitree_rl_mjlab/" + REVISION
)
DIGEST = "7e3735748295bb822d9be90537fa31e882cefe40e523fc00deced383a23ad91c"
DEST = Path(__file__).resolve().parents[1] / "assets/a2/a2.xml"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, help="Path to Unitree a2.xml (offline install)"
    )
    parser.add_argument(
        "--visuals",
        action="store_true",
        help="Copy optional official mesh files from local source",
    )
    args = parser.parse_args()
    if args.visuals and not args.source:
        parser.error("--visuals requires a local source with its assets/ directory")
    if args.source:
        data = args.source.read_bytes()
    else:
        with urlopen(
            SOURCE + "/src/assets/robots/unitree_a2/xmls/a2.xml", timeout=30
        ) as response:
            data = response.read()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError("Unexpected A2 MJCF hash. Supply the pinned Unitree asset.")
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(data)
    if args.visuals:
        shutil.copytree(
            args.source.parent / "assets", DEST.parent / "assets", dirs_exist_ok=True
        )
    print(DEST)


if __name__ == "__main__":
    main()
