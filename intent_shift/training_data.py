"""Reconstruct local model inputs from the pinned annotation-only release."""

from collections import Counter
from itertools import chain
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .corpus import multiwoz, wildchat
from .inputs import attach_inputs

ARTIFACTS = Path("artifacts")
DATASET_REVISION = "dff870bcadd4330157495bfbb6eb851f98902ec8"
COUNTS = {
    "train": (146642, 48546),
    "validation": (9181, 3152),
    "calibration": (9490, 3248),
    "test": (18805, 6254),
}
INPUT_CACHE = ARTIFACTS / "inputs-v0.1.0"
INPUT_SCHEMA = pa.schema(
    [
        ("dialogue_id", pa.string()),
        ("dialogue_group", pa.string()),
        ("message_index", pa.int32()),
        ("source", pa.string()),
        ("transition_type", pa.string()),
        ("target", pa.int8()),
        ("messages", pa.list_(pa.struct([("role", pa.string()), ("content", pa.string())]))),
    ]
)


def check_splits() -> None:
    seen = {key: set() for key in ("dialogue_id", "dialogue_group", "input_group")}
    for split, expected in COUNTS.items():
        path = ARTIFACTS / "v0.1.0" / "data" / f"{split}.parquet"
        table = pq.read_table(path, columns=[*seen, "target", "eligible_binary"])
        labels = Counter(row["target"] for row in table.to_pylist() if row["eligible_binary"])
        if set(labels) != {0, 1} or (labels.total(), labels[1]) != expected:
            raise ValueError(f"{split}: unexpected binary counts {labels}")
        for key in seen:
            values = set(table[key].to_pylist())
            if None in values or seen[key] & values:
                raise ValueError(f"{split}: invalid or overlapping {key}")
            seen[key].update(values)


def raw_dialogues():
    return chain(multiwoz(ARTIFACTS / "raw" / "multiwoz"), wildchat(ARTIFACTS / "raw" / "wildchat"))


def prepare_inputs(split: str) -> Path:
    if split not in COUNTS:
        raise ValueError(f"Unknown split {split}")
    path = INPUT_CACHE / f"{split}.parquet"
    if path.exists():
        return path
    INPUT_CACHE.mkdir(parents=True, exist_ok=True)
    table = pq.read_table(ARTIFACTS / "v0.1.0" / "data" / f"{split}.parquet")
    records = []
    for row in table.to_pylist():
        if row["eligible_binary"]:
            records.append(row)
        elif split == "test" and row["transition_type"] == "AMBIGUOUS":
            records.append(dict(row, target=None))

    tmp = path.with_suffix(".tmp")
    batch = []
    with pq.ParquetWriter(tmp, INPUT_SCHEMA, compression="zstd") as writer:
        for job, row in attach_inputs(raw_dialogues(), records):
            item = {key: row[key] for key in INPUT_SCHEMA.names if key != "messages"}
            item["messages"] = [dict(role=m.role, content=m.content) for m in job.messages]
            batch.append(item)
            if len(batch) == 128:
                writer.write_table(pa.Table.from_pylist(batch, schema=INPUT_SCHEMA))
                batch.clear()
        if batch:
            writer.write_table(pa.Table.from_pylist(batch, schema=INPUT_SCHEMA))
    if pq.ParquetFile(tmp).metadata.num_rows != len(records):
        raise ValueError(f"{split}: reconstructed input count differs")
    tmp.replace(path)
    return path


def input_batches(split: str, batch_size: int = 128):
    path = INPUT_CACHE / f"{split}.parquet"
    for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size):
        yield batch.to_pylist()


if __name__ == "__main__":
    check_splits()
    for name in ("train", "validation"):
        print(f"{name}: {prepare_inputs(name)}", flush=True)
