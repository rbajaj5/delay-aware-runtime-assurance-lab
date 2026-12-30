"""Repeat from this directory, keeping the released tables untouched."""

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

src = Path(__file__).resolve().parent
out = src / "cache" / "new" / "experiments" / src.name


def stage(files, destination):
    destination.mkdir(exist_ok=True, parents=True)
    for f in files:
        dst = destination / f.name
        if dst.exists():
            if f.read_bytes() != dst.read_bytes():
                raise ValueError(f"Script changed: {f.name}")
        else:
            shutil.copyfile(f, dst)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    if out.exists() and not a.resume:
        parser.error("Use --resume for an existing replica")
    stage([*src.glob("*.py"), src / "PROTOCOL.md"], out)
    other = Path("case_studies/harmonic_measure")
    stage(
        [
            (src.parents[1] / other / f)
            for f in ("learn.py", "forecast.py", "run.py", "geometry.py")
        ],
        out.parents[1] / other,
    )
    stage(list((src / "cache").glob("*idx*-ubyte.gz")), out / "cache")
    for cmd in [
        "validate.py",
        "collect.py pilot",
        "collect.py dev",
        "compare.py fit",
        "collect.py test",
        "collect.py extra",
        "compare.py score",
        "compact.py",
        "sensitivity.py",
        "resolution_audit.py",
        "figures.py",
        "test_joint.py",
    ]:
        subprocess.run([sys.executable, "-B", *cmd.split()], cwd=out, check=True)
    print("Replica:", out / "results")


if __name__ == "__main__":
    main()
