"""List missing RussianMultiWOZ annotations for the 21-file Russian release."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

from audit_checkpoint import load


def pending(root, data):
    expected = {
        f"{split}_dialogues_{n:03d}_ru.json"
        for split, count in (("dev", 2), ("test", 2), ("train", 17))
        for n in range(1, count + 1)
    }
    paths = sorted(root.rglob("*dialogues*ru.json"))
    if Counter(p.name for p in paths) != Counter(expected):
        raise ValueError("Expected one copy of each of the 21 Russian dialogue files")
    seen = set()
    rows = []
    for path in paths:
        for obj in json.loads(path.read_text(encoding="utf-8-sig")):
            raw_id = obj["dialogue_id"]
            key = "multiwoz:" + raw_id
            if key in seen:
                raise ValueError(f"Duplicate source ID: {key}")
            seen.add(key)
            turns = [t for t in obj["turns"] if t["utterance"].strip()]
            indices = [i for i, t in enumerate(turns) if t["speaker"] == "USER"]
            jobs = {i: n for n, i in enumerate(indices, 1)}
            records = data.get(key, {})
            if any(jobs.get(i) != n for i, (n, _) in records.items()):
                raise ValueError(f"Checkpoint turn mismatch: {key}")
            # START and AMBIGUOUS are successful annotations, even with shift=null.
            todo = [i for i in indices if i not in records or records[i][1] is None]
            if not todo:
                continue
            reason = (
                "absent" if not records else "partial" if jobs.keys() - records.keys() else "retry"
            )
            rows.append(
                dict(
                    dialogue_id=key,
                    source_id=raw_id,
                    split=path.name.split("_")[0],
                    source_file=path.name,
                    reason=reason,
                    pending_user_turns=" ".join(str(jobs[i]) for i in todo),
                    pending_message_indices=" ".join(map(str, todo)),
                    pending_count=len(todo),
                    pending_transitions=sum(i != indices[0] for i in todo),
                )
            )
    if len(seen) != 10435 or data.keys() - seen:
        raise ValueError("Source IDs do not match the expected release")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("multiwoz", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = load(args.checkpoint)
    if not data.get("multiwoz"):
        parser.error("No RussianMultiWOZ records in checkpoint")
    rows = pending(args.multiwoz, data["multiwoz"])
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "multiwoz_pending.csv").open("w", encoding="utf-8", newline="") as file:
        fields = (
            "dialogue_id",
            "source_id",
            "split",
            "source_file",
            "reason",
            "pending_user_turns",
            "pending_message_indices",
            "pending_count",
            "pending_transitions",
        )
        writer = csv.DictWriter(file, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "multiwoz_pending_ids.txt").open("w", encoding="utf-8") as file:
        file.writelines(r["source_id"] + "\n" for r in rows)
    print("Dialogues:", len(rows), Counter(r["reason"] for r in rows))
    print("Turns:", sum(r["pending_count"] for r in rows))
    print("Transitions:", sum(r["pending_transitions"] for r in rows))
