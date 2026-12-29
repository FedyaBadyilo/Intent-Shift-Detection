"""Build a local Parquet of transitions without source texts or generated explanations."""

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Iterator
from pathlib import Path
from tempfile import NamedTemporaryFile

import pyarrow as pa
import pyarrow.parquet as pq

from .batch import Key, successes
from .corpus import Dialogue, multiwoz, wildchat
from .quality import language
from .schema import binary_target

SCHEMA = pa.schema(
    [
        ("dialogue_id", pa.string()),
        ("source", pa.string()),
        ("source_split", pa.string()),
        ("message_index", pa.int32()),
        ("user_turn", pa.int32()),
        ("transition_type", pa.string()),
        ("shift", pa.int8()),
        ("target", pa.int8()),
        ("annotation_status", pa.string()),
        ("domain", pa.string()),
        ("context_relevant", pa.bool_()),
        ("model", pa.string()),
        ("prompt_version", pa.string()),
        ("language", pa.string()),
        ("valid_prefix", pa.bool_()),
        ("dialogue_group", pa.string()),
        ("input_group", pa.string()),
        ("language_review", pa.bool_()),
        ("eligible_binary", pa.bool_()),
    ]
)


def transitions(dialogues: Iterable[Dialogue], labels: dict[Key, dict]) -> Iterator[dict]:
    for dialogue in dialogues:
        jobs = list(dialogue.jobs())
        if len(jobs) < 2:
            continue
        lang = language(dialogue)
        review = lang is not None and lang != "ru"
        group = dialogue.fingerprint()
        digest = hashlib.sha256()
        start = 0
        for job in jobs:
            for m in job.messages[start:]:
                digest.update(json.dumps([m.role, m.content], ensure_ascii=False).encode())
            start = len(job.messages)
            if job.user_turn == 1:
                continue
            # Update the history even when this particular prediction is missing.
            row = labels.get(job.key)
            if row is None:
                continue
            if row["user_turn"] != job.user_turn:
                raise ValueError(f"Turn mismatch at {job.key}")
            label = row["transition_type"]
            target = binary_target(label)
            yield dict(
                dialogue_id=job.dialogue_id,
                source=job.source,
                source_split=dialogue.split,
                message_index=job.message_index,
                user_turn=job.user_turn,
                transition_type=label,
                shift=row.get("shift"),
                target=target,
                annotation_status="ok",
                domain=row.get("domain"),
                context_relevant=row.get("context_relevant"),
                model=row.get("model"),
                prompt_version=row.get("prompt_version"),
                language=lang,
                valid_prefix=job.valid_prefix,
                dialogue_group=group,
                input_group=digest.hexdigest(),
                language_review=review,
                eligible_binary=job.valid_prefix and not review and target is not None,
            )


def export(rows: Iterable[dict], output: Path) -> Counter:
    counts = Counter()
    buffer = []
    output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with pq.ParquetWriter(path, SCHEMA, compression="zstd") as writer:
            for row in rows:
                counts[row["annotation_status"]] += 1
                counts["eligible_binary"] += row["eligible_binary"]
                counts["language_review"] += row["language_review"]
                buffer.append(row)
                if len(buffer) == 4096:
                    writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
                    buffer.clear()
            if buffer:
                writer.write_table(pa.Table.from_pylist(buffer, schema=SCHEMA))
        path.replace(output)
    finally:
        path.unlink(missing_ok=True)
    return counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=["multiwoz", "wildchat"], required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.suffix != ".parquet" or any(
        args.output.resolve() == p.resolve() for p in args.checkpoint
    ):
        parser.error("Use a separate .parquet output")
    loader = multiwoz if args.source == "multiwoz" else wildchat
    labels = successes(args.checkpoint, args.source)
    print(dict(export(transitions(loader(args.root), labels), args.output)))


if __name__ == "__main__":
    main()
