"""Check fixed splits and data layout without importing the training stack."""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAMES = ("train", "valid", "test")


def check_data(data_root, task="both", install_splits=False, limit=None, split="0.05-0.05-0.9__full", verify_release=True):
    data_root = Path(data_root).expanduser().resolve()
    split_dir = data_root / "split" / split
    release = ROOT / "data" / "splits" / split
    if install_splits:
        # Validate every existing file before making any copy.
        for name in NAMES:
            target = split_dir / f"{name}.txt"
            source = release / target.name
            if not source.is_file():
                raise ValueError(f"No bundled split: {split}")
            if target.exists() and target.read_bytes() != source.read_bytes():
                raise ValueError(f"Different existing split; use a separate dataset copy or resolve manually: {target}")
        split_dir.mkdir(parents=True, exist_ok=True)
        for name in NAMES:
            source = release / f"{name}.txt"
            target = split_dir / source.name
            if not target.exists():
                shutil.copyfile(source, target)
    digest = hashlib.sha256()
    members = {}
    for name in NAMES:
        path = split_dir / f"{name}.txt"
        if not path.is_file():
            raise ValueError(f"Missing {path}. Use --install-splits for the bundled paper split.")
        payload = path.read_bytes()
        if verify_release and (not (release / path.name).exists() or payload != (release / path.name).read_bytes()):
            raise ValueError(f"Split differs from this release: {path}")
        digest.update(name.encode() + b"\0" + payload + b"\0")
        rows = [line.strip() for line in payload.decode("utf-8-sig").splitlines() if line.strip()]
        if not rows or len(set(rows)) != len(rows):
            raise ValueError(f"Empty split or duplicate graphs: {path}")
        if any(Path(row).is_absolute() or ".." in Path(row).parts or ":" in row or "\\" in row for row in rows):
            raise ValueError(f"Expected portable, relative graph identifiers: {path}")
        members[name] = rows
    for i, left in enumerate(NAMES):
        for right in NAMES[i + 1:]:
            if set(members[left]) & set(members[right]):
                raise ValueError(f"Graph overlap between {left} and {right}")
    missing = []
    checked = 0
    for name in NAMES:
        for graph in members[name][:limit] if limit else members[name]:
            checked += 1
            for filename in ("signed_edge.csv", "node-feat.csv", "prob.csv"):
                path = data_root / graph / "raw" / filename
                if not path.is_file() or path.stat().st_size == 0:
                    if len(missing) < 10:
                        missing.append(str(path))
    if missing:
        raise ValueError("Missing/empty graph files (first 10):\n" + "\n".join(missing))
    labels = data_root / "npz" / "labels.npz"
    if task in ("egi", "both") and (not labels.is_file() or labels.stat().st_size == 0):
        raise ValueError(f"EGI requires a nonempty {labels}")
    return {"split": split, "split_sha256": digest.hexdigest(),
            "counts": {name: len(rows) for name, rows in members.items()},
            "graphs_checked": checked, "check": "file presence, nonempty files, split identity and disjointness",
            "labels_archive": "required and present; contents not loaded" if task in ("egi", "both") else "not required for SPP"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--task", choices=("egi", "spp", "both"), default="both")
    parser.add_argument("--install-splits", action="store_true")
    parser.add_argument("--limit", type=int, help="Only check the first N graph folders per split.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        print(json.dumps(check_data(args.data_root, args.task, args.install_splits, args.limit), indent=2))
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Data check failed: {exc}\n")


if __name__ == "__main__":
    main()
