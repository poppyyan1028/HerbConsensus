"""Verify input hashes without installing the ML stack."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "profile",
        choices=("local", "course", "quick", "training", "model"),
        nargs="?",
        default="local",
    )
    parser.add_argument("--model", type=Path, default=ROOT / "models/bge-large-zh-v1.5")
    args = parser.parse_args()
    report = json.loads((ROOT / "reproduction.json").read_text(encoding="utf8"))
    inputs = report["input_sha256"]
    prefixes = {
        "local": ("data/",),
        "quick": ("data/course/", "data/reference/", "data/leaflets.npz"),
        "course": (
            "data/course/",
            "data/features/herb_bge",
            "data/features/symptom_bge",
        ),
        "training": ("data/course/", "data/features/", "data/leaflets.npz"),
    }
    if args.profile == "model":
        base, files = args.model, report["encoder_sha256"]
    else:
        base = ROOT
        files = {
            k: v for k, v in inputs.items() if k.startswith(prefixes[args.profile])
        }
    failed = 0
    for name, expected in files.items():
        path = base / name
        status = "MISSING"
        if path.is_file():
            with path.open("rb") as stream:
                status = (
                    "OK"
                    if hashlib.file_digest(stream, "sha256").hexdigest() == expected
                    else "DIFF"
                )
        print(f"{status:7} {name}")
        failed += int(status != "OK")
    if failed:
        raise SystemExit(f"{failed} of {len(files)} files missing or different")


if __name__ == "__main__":
    main()
