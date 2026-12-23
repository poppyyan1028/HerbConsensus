"""Build a source-only archive from an explicit allowlist, including this script."""

from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parent
FILES = (
    ".gitignore",
    "README.md",
    "requirements.txt",
    "requirements-train.txt",
    "reproduction.json",
    "verify.py",
    "package.py",
    "herb/__init__.py",
    "herb/__main__.py",
    "herb/data.py",
    "herb/leaflets.py",
    "herb/training.py",
    "herb/ranking.py",
    "herb/pipeline.py",
    "herb/validation.py",
    "tests/test_core.py",
)


def main():
    output = ROOT / "outputs/HerbConsensus-source.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "w", compression=ZIP_DEFLATED) as archive:
        for name in FILES:
            source = ROOT / name
            if not source.resolve().is_relative_to(ROOT) or source.is_symlink():
                raise ValueError(f"Unexpected path: {name}")
            archive.write(source, "HerbConsensus/" + name)
    print(f"{len(FILES)} source files: {output}")


if __name__ == "__main__":
    main()
