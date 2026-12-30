"""Optional second check against the upstream JSON Schemas (requires network)."""
import argparse
import json
from pathlib import Path
from urllib.request import urlopen

from jsonschema import Draft202012Validator
from referencing import Registry, Resource

REV = "19b2ecc0050fa49dcf5921daf2f50cd1877b493c"
ROOT = Path(__file__).resolve().parent
BASE = f"https://raw.githubusercontent.com/harbor-framework/atif/{REV}/spec/v2.0/schema/"


def validate(root=ROOT):
    resources = {}
    for name in ("common-defs", "canonical-actions", "atif-record"):
        with urlopen(BASE+name+".schema.json", timeout=20) as response:
            spec = json.load(response)
        resources[spec["$id"]] = Resource.from_contents(spec)
    registry = Registry().with_resources(resources.items())
    validator = Draft202012Validator(spec, registry=registry)
    count = 0
    files = sorted((root / "traces").glob("*.jsonl"))
    if not files:
        raise ValueError("No trace files")
    files.extend([root / "evidence" / f"retry.{kind}.jsonl" for kind in ("atif-e", "atif")])
    for file in files:
        for line, raw in enumerate(file.read_bytes().splitlines(),1):
            errors = list(validator.iter_errors(json.loads(raw)))
            if errors:
                print(file.name, line, errors[0].json_path)
                raise errors[0]
            count += 1
    print(f"{len(files)} files, {count} records including example copies, zero schema errors")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root", type=Path, nargs="?", default=ROOT)
    validate(parser.parse_args().root)
