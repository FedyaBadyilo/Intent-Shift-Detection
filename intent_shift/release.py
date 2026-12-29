"""Build disjoint splits from local, text-free annotation exports."""

import argparse
import hashlib
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from .export import SCHEMA
from .schema import SHIFT, binary_target

# Earlier splits have precedence when two dialogues share prediction inputs.
SPLITS = ("test", "validation", "calibration", "train")


def split_for(source: str, original: str | None, group: str) -> str:
    """Assign the entire dialogue, independently of labels or input file order."""
    digest = hashlib.sha256(f"42:{group}".encode()).digest()
    bucket = int.from_bytes(digest, "big") % 100
    if source == "multiwoz":
        if original in {"train", "test"}:
            return original
        if original == "dev":
            return "validation" if bucket < 50 else "calibration"
    if source == "wildchat" and original is None:
        if bucket < 80:
            return "train"
        if bucket < 85:
            return "validation"
        if bucket < 90:
            return "calibration"
        return "test"
    raise ValueError(f"Unknown source or split: {source}, {original}")


def partition(rows: list[dict]) -> tuple[dict[str, list[dict]], Counter]:
    counts = Counter()
    dialogues: dict[str, list[dict]] = {}
    labels: dict[str, str] = {}
    conflicts = set()
    for row in rows:
        if row["annotation_status"] != "ok" or not row["valid_prefix"]:
            counts["missing_or_invalid"] += 1
            continue
        label = row["transition_type"]
        target = binary_target(label)
        if (
            row["user_turn"] < 2
            or row["shift"] != SHIFT[label]
            or row["target"] != target
            or row["eligible_binary"] != (target is not None and not row["language_review"])
        ):
            raise ValueError(f"Inconsistent label for {row['dialogue_id']}")
        key = row["input_group"]
        if labels.setdefault(key, label) != label:
            conflicts.add(key)
        dialogues.setdefault(row["dialogue_id"], []).append(row)

    parts: dict[str, list[dict]] = {split: [] for split in SPLITS}
    assignments = {}
    for uid, turns in dialogues.items():
        first = turns[0]
        group = first["dialogue_group"]
        if any(
            t["dialogue_group"] != group or t["source_split"] != first["source_split"]
            for t in turns
        ):
            raise ValueError(f"Inconsistent dialogue {uid}")
        assignments[uid] = split_for(first["source"], first["source_split"], group)

    seen_dialogues = set()
    input_splits = {}
    for uid in sorted(dialogues, key=lambda uid: (SPLITS.index(assignments[uid]), uid)):
        turns = dialogues[uid]
        group = turns[0]["dialogue_group"]
        split = assignments[uid]
        if group in seen_dialogues:
            counts["duplicate_dialogue_rows"] += len(turns)
            continue
        # A dropped input may still occur in the history of a later prediction.
        if any(input_splits.get(t["input_group"], split) != split for t in turns):
            counts["cross_split_dialogue_rows"] += len(turns)
            continue
        seen_dialogues.add(group)
        for row in sorted(turns, key=lambda t: t["message_index"]):
            key = row["input_group"]
            if key in conflicts:
                counts["conflicting_input_rows"] += 1
            elif key in input_splits:
                counts["duplicate_input_rows"] += 1
            else:
                parts[split].append(row)
            input_splits[key] = split
    return parts, counts


def build(wildchat: Path, multiwoz: Path, output: Path) -> None:
    if output.exists():
        raise FileExistsError(f"Choose a new release directory: {output}")
    rows = []
    for source, path in (("wildchat", wildchat), ("multiwoz", multiwoz)):
        table = pq.read_table(path, columns=SCHEMA.names)
        if table.schema != SCHEMA or not len(table) or set(table["source"].to_pylist()) != {source}:
            raise ValueError(f"Invalid export: {path}")
        rows.extend(table.to_pylist())
    parts, counts = partition(rows)
    print("Excluded:", dict(counts))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp) / "data"
        folder.mkdir()
        for split, items in parts.items():
            if not items:
                raise ValueError(f"Empty split: {split}")
            table = pa.Table.from_pylist(items, schema=SCHEMA)
            pq.write_table(table, folder / f"{split}.parquet", compression="zstd")
            print(split, len(items), "binary", sum(r["eligible_binary"] for r in items))
        folder.rename(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wildchat", type=Path, required=True)
    parser.add_argument("--multiwoz", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.wildchat, args.multiwoz, args.output)


if __name__ == "__main__":
    main()
