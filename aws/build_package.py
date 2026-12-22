"""Build a Linux x86_64 (Python 3.13) Lambda deployment package without Docker."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

CLOUD_EVAL_DIR = Path(__file__).resolve().parents[1]
AWS_DIR = CLOUD_EVAL_DIR / "aws"
BUILD_DIR = AWS_DIR / ".build"
PKG_DIR = BUILD_DIR / "package"


def main() -> None:
    if PKG_DIR.exists():
        shutil.rmtree(PKG_DIR)
    PKG_DIR.mkdir(parents=True, exist_ok=True)

    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--platform",
            "manylinux2014_x86_64",
            "--only-binary=:all:",
            "--python-version",
            "3.13",
            "--implementation",
            "cp",
            "--target",
            str(PKG_DIR),
            "pydantic>=2.10,<3",
        ],
        check=True,
    )

    shutil.copytree(
        CLOUD_EVAL_DIR / "src",
        PKG_DIR / "src",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )

    pkg_aws = PKG_DIR / "aws"
    pkg_aws.mkdir(parents=True, exist_ok=True)
    shutil.copy2(AWS_DIR / "__init__.py", pkg_aws / "__init__.py")
    shutil.copy2(AWS_DIR / "handlers.py", pkg_aws / "handlers.py")

    print(f"Lambda package built at: {PKG_DIR}")


if __name__ == "__main__":
    main()
