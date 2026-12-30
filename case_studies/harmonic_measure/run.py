"""CPU smoke, GPU sweep, and restart from complete run blocks."""

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

from forecast import dump, evaluate, fit, save, series
from geometry import simulate
from learn import ARMS, TASKS, train


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def command(*args):
    return subprocess.check_output(args, text=True, timeout=15).strip()


def monitor(done, rows):
    start = time.perf_counter()
    while not done.is_set():
        report = command(
            "nvidia-smi",
            "--query-gpu=index,utilization.gpu,memory.used,power.draw",
            "--format=csv,nounits,noheader",
        )
        for r in report.splitlines():
            index, busy, mem, power = map(str.strip, r.split(","))
            rows.append(
                dict(
                    elapsed_s=round(time.perf_counter() - start, 3),
                    index=index,
                    utilization_percent=busy,
                    used_MiB=mem,
                    power_W=power,
                )
            )
        done.wait(0.5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("smoke", "full", "resume"))
    args = parser.parse_args()
    smoke = args.mode == "smoke"
    torch.set_num_threads(2)
    root = Path("smoke" if smoke else "results")
    root.mkdir(exist_ok=True)
    n = 4 if smoke else 64
    devices = (
        [torch.device("cpu")]
        if smoke
        else [torch.device(f"cuda:{i}") for i in range(torch.cuda.device_count())]
    )
    if not devices:
        sys.exit("CUDA required for full study")
    spec = {
        "seeds_per_block": n,
        "torch": str(torch.__version__),
        "gpu": [] if smoke else [torch.cuda.get_device_name(d) for d in devices],
        "numpy": np.__version__,
        "python": platform.python_version(),
        "system": platform.system(),
        "driver": None
        if smoke
        else command(
            "nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"
        ),
        "hashes": {
            k: sha(k)
            for k in ("PROTOCOL.md", "geometry.py", "learn.py", "forecast.py", "run.py")
        },
    }
    manifest = root / "manifest.json"
    if manifest.exists() and not smoke:
        if args.mode != "resume":
            sys.exit("Use resume to protect existing run")
        data = json.loads(manifest.read_text())
        if data["spec"] != spec:
            sys.exit("Run parameters or code changed")
    else:
        data = dict(
            spec=spec,
            base_commit=command("git", "rev-parse", "HEAD"),
            blocks={},
            files={},
        )
        dump(manifest, data)
    lock = threading.Lock()

    def verified(key):
        if key not in data["files"]:
            return False
        if sha(root / key) != data["files"][key]:
            raise ValueError("Changed artifact: " + key)
        return True

    def record(key):
        data["files"][key] = sha(root / key)
        dump(manifest, data)

    def worker(device, items):
        for phase, task, width, arm in items:
            key = f"{phase}_{task}_{width}_{arm}.csv"
            if verified(key):
                continue
            # Arms share training data; task/width/phase streams do not overlap.
            first = (
                (10000 if phase == "dev" else 50000)
                + 1000 * TASKS.index(task)
                + 100 * width
            )
            seeds = list(range(first, first + n))
            start = time.perf_counter()
            rows, timing = train(task, width, arm, seeds, device, smoke)
            save(root / key, rows)
            if series(root / key)[0] != seeds:
                raise ValueError("Incomplete block")
            with lock:
                data["blocks"][key] = dict(
                    seeds=seeds,
                    device=str(device),
                    seconds=time.perf_counter() - start,
                    batch_seconds=timing,
                    mc_seed=4000000 + first,
                )
                record(key)
                print(
                    key,
                    len(rows),
                    round(time.perf_counter() - start, 2),
                    "s",
                    flush=True,
                )

    done = threading.Event()
    telemetry = []
    observer = threading.Thread(target=monitor, args=(done, telemetry))
    if not smoke:
        for d in devices:
            if torch.cuda.mem_get_info(d)[0] < 2**32:
                sys.exit("GPU busy; resume later")
        observer.start()
    try:
        if not verified("brownian.json"):
            dump(root / "brownian.json", simulate(devices[0], smoke))
            record("brownian.json")
        for phase in ("dev", "test"):
            jobs = [
                (phase, t, d, "normal")
                for t in TASKS[: 2 if phase == "dev" else 3]
                for d in (2, 8)
            ]
            if phase == "test":
                jobs.extend((phase, "moons", d, a) for d in (2, 8) for a in ARMS[1:])
            with ThreadPoolExecutor(len(devices)) as pool:
                futures = [
                    pool.submit(worker, d, jobs[i :: len(devices)])
                    for i, d in enumerate(devices)
                ]
                for future in futures:
                    future.result()
            if phase == "dev":
                for width in (2, 8):
                    name = f"frozen_{width}.json"
                    if not verified(name):
                        dump(root / name, fit(root, width))
                        record(name)
        evaluate(root)
    finally:
        done.set()
        if not smoke:
            observer.join()
            if telemetry:
                i = len(list(root.glob("gpu_*.csv")))
                save(root / f"gpu_{i}.csv", telemetry)
    print("Completed", len(data["blocks"]), "blocks")


if __name__ == "__main__":
    main()
