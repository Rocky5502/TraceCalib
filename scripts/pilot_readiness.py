from __future__ import annotations

import argparse
import json
from pathlib import Path

from tracecalib.pilot import assess_readiness


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", type=Path, default=Path("artifacts/pilot_readiness.json"))
    args = parser.parse_args()
    report = assess_readiness()
    args.write.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(report.as_dict(), indent=2)
    args.write.write_text(payload + "\n", encoding="utf-8")
    print(payload)


if __name__ == "__main__":
    main()
