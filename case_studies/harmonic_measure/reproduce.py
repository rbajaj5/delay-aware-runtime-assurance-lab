"""Run a fresh CUDA study without altering the published observations."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPLICA = HERE / "cache" / "replica"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true", help="reuse matching blocks")
    args = parser.parse_args()
    if REPLICA.exists() and not args.resume:
        parser.error("Replica exists. Use --resume to check and reuse it.")
    REPLICA.mkdir(parents=True, exist_ok=True)
    for name in (
        "PROTOCOL.md",
        "FOLLOWUP.md",
        "run.py",
        "learn.py",
        "geometry.py",
        "forecast.py",
        "followup.py",
        "benchmark.py",
        "figures.py",
        "test_meter.py",
    ):
        src, dst = HERE / name, REPLICA / name
        if not dst.exists():
            shutil.copyfile(src, dst)
        elif dst.read_bytes() != src.read_bytes():
            parser.error(f"Replica has different source: {name}. Use a clean checkout.")

    def run(*command):
        subprocess.run(
            [sys.executable, "-B", "-X", "utf8", *command], cwd=REPLICA, check=True
        )

    run("run.py", "resume" if args.resume else "full")
    run("followup.py")
    run("benchmark.py")
    run("figures.py")
    run("-m", "unittest", "-v", "test_meter")
    print("Reproduction:", REPLICA / "results")


if __name__ == "__main__":
    main()
