from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracecalib.rq4.approval import build_approval_artifacts


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build RQ4 human-approval and blinded validation queues"
    )
    parser.add_argument(
        "--actor", type=Path, default=Path("artifacts/private/aidev_actor_validation_packet.csv")
    )
    parser.add_argument(
        "--annotations",
        type=Path,
        default=Path("artifacts/private/aidev_rq4_annotation_packet.csv"),
    )
    parser.add_argument("--codebook", type=Path, default=Path("docs/RQ4_ANNOTATION_CODEBOOK.md"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/private/rq4_assistance"))
    args = parser.parse_args()
    manifest = build_approval_artifacts(
        args.actor, args.annotations, args.output_dir, args.codebook
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
