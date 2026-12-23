"""HerbConsensus reproduction commands."""

import argparse

from threadpoolctl import threadpool_limits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cmd = commands.add_parser("prepare", help="Extract symptom and ingredient matrices")
    cmd.add_argument(
        "--download",
        action="store_true",
        help="Download the external parquet if missing",
    )
    cmd = commands.add_parser(
        "encode", help="Generate the 1024-dimensional name embeddings"
    )
    cmd.add_argument(
        "--model",
        default="BAAI/bge-large-zh-v1.5",
        help="Local model directory or Hub ID",
    )
    cmd.add_argument(
        "--output", help="Optional alternative destination for embedding checks"
    )
    cmd = commands.add_parser(
        "train", help="Fit the supervised and pseudo-label models on CPU"
    )
    cmd.add_argument(
        "--smoke",
        action="store_true",
        help="One epoch per model in a separate directory",
    )
    cmd.add_argument(
        "--branch",
        choices=("all", "champ3", "extra5", "student", "holdout"),
        default="all",
    )
    for name in ("predict", "validate"):
        cmd = commands.add_parser(
            name,
            help="Export three submissions"
            if name == "predict"
            else "Evaluate holdout and 6 x 5 grouped folds",
        )
        cmd.add_argument(
            "--source", choices=("reference", "full", "smoke"), default="reference"
        )
        if name == "predict":
            cmd.add_argument(
                "--check",
                action="store_true",
                help="Fail if any CSV differs from its historical digest",
            )
    args = parser.parse_args()
    if args.command == "encode":
        from .training import encode

        encode(args.model, args.output)
    elif args.command == "train":
        from .training import train

        train(args.smoke, args.branch)
    else:
        from .pipeline import run

        with threadpool_limits(limits=4):
            if args.command == "prepare":
                from .leaflets import prepare

                prepare(args.download)
            else:
                run(args.command, args.source, getattr(args, "check", False))


if __name__ == "__main__":
    try:
        main()
    except FileNotFoundError as exc:
        raise SystemExit(
            f"Missing input {exc.filename}. See README.md for data preparation and --source."
        ) from exc
