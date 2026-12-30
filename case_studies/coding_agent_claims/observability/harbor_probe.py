"""Probe stock ATIF and two optional, separately checked-out upstream snapshots.

All inputs here are synthetic. No discovery in any user's sessions directory.
"""

import argparse
import json
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent
PINS = {
    "44": "7ce19d6b04e1649c5c2c7891eb5f0eafb1e78123",
    "57": "ffb6ee72272a7b4e3e63b5cd966f34f626a610be",
    "58": "c93bfb2ed9918b6b9657dc32e45ee796163b7c20",
}


def compaction():
    from atif.adapters.claude_code.translator import translate_claude_code

    rows = [
        {
            "type": "user",
            "uuid": "u",
            "message": {"role": "user", "content": "Inspect the settings."},
        },
        {
            "type": "assistant",
            "parentUuid": "u",
            "uuid": "a",
            "message": {
                "role": "assistant",
                "id": "msg-1",
                "content": [{"type": "text", "text": "Review started."}],
            },
        },
        {
            "type": "system",
            "subtype": "compact_boundary",
            "uuid": "b",
            "parentUuid": "a",
            "content": "Conversation compacted",
            "compactMetadata": {
                "trigger": "auto",
                "preTokens": 12000,
                "postTokens": 720,
            },
        },
        {
            "type": "user",
            "uuid": "s",
            "parentUuid": "b",
            "isCompactSummary": True,
            "message": {"role": "user", "content": "Inspect settings before writing."},
        },
    ]
    for i, r in enumerate(rows):
        r.update(sessionId="demo", timestamp=f"2000-01-01T00:00:0{i}Z")
    out = translate_claude_code(rows, session_id="demo", trajectory_id="worker")
    return [
        {
            "event_ids": step.event_ids,
            "tokens_after": step.compaction.tokens_after,
            "summary": step.compaction.summary,
        }
        for trajectory in out.trajectories
        for step in trajectory.steps
        if step.compaction
    ]


def lineage():
    from atif.adapters import discover_sessions

    sessions = {
        "desk": "cli",
        "worker": {"subagent": {"thread_spawn": {"parent_thread_id": "desk"}}},
        "peer": "cli",
    }
    with TemporaryDirectory() as d:
        root = Path(d)
        for thread, source in sessions.items():
            data = {
                "type": "session_meta",
                "timestamp": "2000-01-01T00:00:00Z",
                "payload": {"id": thread, "source": source},
            }
            (root / f"rollout-{thread}.jsonl").write_text(
                json.dumps(data) + "\n", encoding="utf8"
            )
        refs = discover_sessions("codex", location=root)
        if len(refs) != len(sessions):
            raise ValueError("Unexpected discovery count")
        return {
            r.session_id: r.parent_session_id
            for r in sorted(refs, key=lambda r: r.session_id)
        }


def probe(pr):
    if pr != "stock":
        src = (
            ROOT
            / ".cache"
            / "harbor"
            / ("atif-" + PINS[pr])
            / "sdks"
            / "python"
            / "src"
        )
        if not (src / "atif" / "__init__.py").is_file():
            raise FileNotFoundError(src)
        # Some Windows checkouts put the nested adapter modules past MAX_PATH.
        if sys.platform == "win32":
            src = Path("\\\\?\\" + str(src))
        sys.path.insert(0, str(src))
        import atif

        if not Path(atif.__file__).resolve().samefile(src / "atif" / "__init__.py"):
            raise RuntimeError("Snapshot not loaded")
    elif version("atif") != "2.0.0":
        raise RuntimeError("Install the pinned requirements first")
    return {
        "version": PINS.get(pr, "2.0.0"),
        "compactions": compaction(),
        "parents": lineage(),
    }


def compare():
    results = {}
    for ref in ["stock", "44", "58"]:
        cmd = [
            sys.executable,
            "-I",
            "-B",
            str(Path(__file__).resolve()),
            "--probe",
            ref,
        ]
        results[ref] = json.loads(subprocess.check_output(cmd))
    print(json.dumps(results, indent=2, sort_keys=True))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", choices=["stock", "44", "58"])
    mode = parser.parse_args().probe
    if mode:
        print(json.dumps(probe(mode)))
    else:
        report = compare()
        (ROOT / "adapter_check.json").write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf8"
        )
