"""Write the approved criteria before generating a validation graph."""

import argparse
from pathlib import Path

from .common import LOG, criteria_for, json_text, read_criteria, require, sha256, stage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("smoke", "full"), required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    args = parser.parse_args()
    with stage(args.evidence, "freeze_criteria"):
        path = args.evidence / "criteria_frozen.json"
        if path.exists():
            require(read_criteria(args.evidence)["mode"] == args.mode, "Frozen mode differs")
        else:
            require(not (args.evidence / "metadata.json").exists(), "Freeze criteria before running")
            with path.open("xb") as stream:
                stream.write(json_text(criteria_for(args.mode)).encode("utf-8"))
        LOG.info("Frozen criteria SHA-256 %s", sha256(path))
        print(sha256(path))


if __name__ == "__main__":
    main()
