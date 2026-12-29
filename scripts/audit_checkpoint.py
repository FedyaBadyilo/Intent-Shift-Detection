"""Read-only checks for llm_1_checkpoint.jsonl. Optional inputs are the original corpora."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

SHIFT = {
    **dict.fromkeys(("CONTINUE", "CLARIFY", "REFINE", "CORRECT", "RETRY"), 0),
    **dict.fromkeys(("NEW_RELATED", "NEW_UNRELATED", "ADD_GOAL", "RETURN"), 1),
    **dict.fromkeys(("START", "SOCIAL", "CANCEL", "AMBIGUOUS"), None),
}


def load(path):
    rows = defaultdict(dict)
    retries = 0
    with path.open(encoding="utf-8") as file:
        for line_no, line in enumerate(file, 1):
            r = json.loads(line)
            source, key = r["source"], r["dialogue_id"]
            n, i = r["user_turn"], r["message_index"]
            if not key.startswith(source + ":") or n < 1 or i < 0:
                raise ValueError(f"Invalid identifier at line {line_no}")
            label = None
            if r["status"] == "ok":
                label, y = r["transition_type"], r["shift"]
                if (
                    label not in SHIFT
                    or SHIFT[label] != y
                    or (y is not None and type(y) is not int)
                ):
                    raise ValueError(f"Invalid label at line {line_no}")
                if n == 1 and label != "START":
                    raise ValueError(f"First turn is not START at line {line_no}")
            turn = (i, r["cache_key"], label)
            prev = rows[key].get(n)
            if prev:
                retries += 1
                if prev[:2] != turn[:2] or (prev[2] and label and prev != turn):
                    raise ValueError(f"Conflicting annotations at line {line_no}")
                if prev[2]:
                    continue
            rows[key][n] = turn
    print("Repeated records:", retries)
    data = defaultdict(dict)
    for key, turns in rows.items():
        if len({v[0] for v in turns.values()}) != len(turns):
            raise ValueError(f"Duplicate message index in {key}")
        data[key.split(":", 1)[0]][key] = {i: (n, label) for n, (i, _, label) in turns.items()}
    return data


def target(label):
    if label is None or label in ("START", "AMBIGUOUS"):
        return None
    return int(SHIFT[label] == 1)


def summary(dialogues):
    labels = Counter(label for turns in dialogues.values() for n, label in turns.values() if n > 1)
    pos = sum(v for k, v in labels.items() if target(k) == 1)
    total = sum(v for k, v in labels.items() if target(k) is not None)
    return dict(
        dialogues=len(dialogues),
        transitions=sum(labels.values()),
        failed=labels[None],
        start=labels["START"],
        ambiguous=labels["AMBIGUOUS"],
        mvp=total,
        positive=pos,
    )


def audit_woz(root, data):
    splits = defaultdict(dict)
    seen = set()
    switches = repeats = changed = detected = 0
    for path in sorted(root.rglob("*dialogues*ru.json")):
        split = path.name.split("_")[0]
        for obj in json.loads(path.read_text(encoding="utf-8-sig")):
            key = "multiwoz:" + obj["dialogue_id"]
            if key not in data or key in seen:
                continue
            seen.add(key)
            splits[split][key] = data[key]
            if split not in ("train", "dev"):
                continue
            history = []
            for i, t in enumerate(obj["turns"]):
                if t["speaker"] != "USER":
                    continue
                active = [
                    (f["service"], f["state"]["active_intent"])
                    for f in t["frames"]
                    if f.get("state", {}).get("active_intent", "NONE") != "NONE"
                ]
                n, label = data[key].get(i, (len(history) + 1, None))
                if n != len(history) + 1:
                    raise ValueError(f"Turn mismatch in {key}")
                history.append((active[0] if len(active) == 1 else None, target(label)))
                if len(history) >= 2:
                    (prev, _), (curr, pred) = history[-2:]
                    if prev and curr and prev[0] != curr[0] and pred is not None:
                        changed += 1
                        detected += pred
                if len(history) < 3:
                    continue
                (a, _), (b, y), (c, z) = history[-3:]
                # A service change followed by the same service and active intent.
                if a and b and b == c and a[0] != b[0] and y == 1 and z is not None:
                    switches += 1
                    repeats += z
    for split, subset in splits.items():
        print("multiwoz", split, summary(subset))
    print("Unmatched MultiWOZ IDs:", len(data) - len(seen))
    print("SHIFT on a service change (train + dev):", detected, "/", changed)
    print("Second SHIFT after a service change (train + dev):", repeats, "/", switches)


def audit_wild(root, data):
    import pyarrow.parquet as pq

    seen = set()
    prefixes = defaultdict(list)
    repeated = Counter()
    index = -1
    columns = [
        "conversation_hash",
        "conversation.list.element.content",
        "conversation.list.element.role",
    ]
    for path in sorted(root.rglob("*.parquet")):
        parquet = pq.ParquetFile(path)
        if "conversation_hash" not in parquet.schema_arrow.names:
            raise ValueError(f"Expected only ru-wildchat-v1 shards, found {path}")
        for batch in parquet.iter_batches(batch_size=512, columns=columns):
            for obj in batch.to_pylist():
                index += 1
                key = "wildchat:" + obj["conversation_hash"]
                if key in seen:
                    key += f"#{index}"
                seen.add(key)
                if key not in data:
                    continue
                digest = hashlib.sha256()
                i, n = -1, 0
                previous = None
                for msg in obj["conversation"]:
                    role, text = msg["role"], (msg["content"] or "").strip()
                    if role not in ("user", "assistant") or not text:
                        continue
                    i += 1
                    digest.update(role.encode() + b"\0" + text.encode() + b"\0")
                    if role == "user":
                        n += 1
                        if i in data[key]:
                            turn, label = data[key][i]
                            if turn != n:
                                raise ValueError(f"Turn mismatch in {key}")
                            if target(label) is not None:
                                prefixes[digest.digest()].append(target(label))
                                if text == previous:
                                    repeated[target(label)] += 1
                        previous = text
    print("Unmatched WildChat IDs:", len(data.keys() - seen))
    print("WildChat matched MVP inputs:", sum(map(len, prefixes.values())))
    print("Distinct inputs:", len(prefixes))
    print("Repeated input groups:", sum(len(x) > 1 for x in prefixes.values()))
    print("Groups with conflicting binary labels:", sum(len(set(x)) > 1 for x in prefixes.values()))
    print("SHIFT on identical consecutive user texts:", repeated[1], "/", sum(repeated.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--multiwoz", type=Path, help="Russian-MultiWOZ repository root")
    parser.add_argument(
        "--wildchat", type=Path, help="Directory with only ru-wildchat-v1 shards (needs pyarrow)"
    )
    args = parser.parse_args()
    data = load(args.checkpoint)
    for source, dialogues in data.items():
        print(source, summary(dialogues))
    if args.multiwoz:
        audit_woz(args.multiwoz, data["multiwoz"])
    if args.wildchat:
        audit_wild(args.wildchat, data["wildchat"])
