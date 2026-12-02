"""Rebuild the attributed 4,096-conversation subset from the pinned public source."""
import argparse
import hashlib
import json
import tempfile
from pathlib import Path
from urllib.request import Request, urlopen


def prepare(config, path):
    if path.exists():
        if hashlib.sha256(path.read_bytes()).hexdigest() == config["dataset_sha256"]:
            return
        raise ValueError(f"Existing {path} has a different SHA-256")
    url = (f'https://huggingface.co/datasets/{config["dataset_repo"]}/resolve/'
           f'{config["dataset_revision"]}/{config["dataset_file"]}')
    path.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    seen = set()
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        temp_path = Path(tmp.name)
    try:
        # Only the first 4,096 distinct UUIDs are needed from the upstream file.
        with urlopen(Request(url, headers={"User-Agent": "KV-Dance-data"}), timeout=120) as src, temp_path.open("wb") as dst:
            for raw in src:
                record = json.loads(raw)
                uid = record["uuid"]
                if uid in seen:
                    continue
                seen.add(uid)
                line = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
                dst.write(line)
                digest.update(line)
                if len(seen) == config["dataset_records"]:
                    break
        if len(seen) != config["dataset_records"] or digest.hexdigest() != config["dataset_sha256"]:
            raise ValueError(f"Upstream subset mismatch after {len(seen)} rows: {digest.hexdigest()}")
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--config", type=Path, default=Path(__file__).with_name("config.json"))
    cli.add_argument("--output", type=Path, default=Path("data/nemotron-off.jsonl"))
    args = cli.parse_args()
    prepare(json.loads(args.config.read_text()), args.output)
    print(f"Verified {args.output}")
