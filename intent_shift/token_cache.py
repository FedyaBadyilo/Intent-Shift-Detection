"""On-disk token caches for an exact encoder, input rule, data split and length."""

import hashlib
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from . import model_input
from .experiment_log import atomic_json
from .training_data import ARTIFACTS, input_batches, prepare_inputs

CACHE = ARTIFACTS / "token-cache"
TOKEN_SCHEMA = pa.schema(
    [
        ("ids", pa.list_(pa.int32())),
        ("type_boundary", pa.int16()),
        ("target", pa.int8()),
        ("source", pa.string()),
        ("transition_type", pa.string()),
        ("dialogue_group", pa.string()),
        ("previous_dropped", pa.bool_()),
    ]
)


def build_cache(tokenizer, split, config):
    names = ("model", "revision", "limit", "mode")
    rule = hashlib.sha256(Path(model_input.__file__).read_bytes()).hexdigest()[:10]
    cache_key = repr([config[name] for name in names] + [rule]).encode()
    directory = CACHE / hashlib.sha256(cache_key).hexdigest()[:16]
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{split}.parquet"
    if path.exists():
        return path
    prepare_inputs(split)
    print(f"Tokenizing {split}: {config['model']} {config['mode']} {config['limit']}", flush=True)
    tmp = path.with_suffix(".tmp")
    stats = defaultdict(Counter)
    with pq.ParquetWriter(tmp, TOKEN_SCHEMA, compression="zstd") as writer:
        for examples in input_batches(split):
            orders = []
            text_index = {}
            for row in examples:
                messages = model_input.relevant_messages(row["messages"], config["mode"])
                indexes = []
                for i, message in enumerate(messages):
                    text = model_input.message_text(message, i == len(messages) - 1)
                    indexes.append(text_index.setdefault(text, len(text_index)))
                orders.append((messages, indexes))
            tokens = tokenizer(list(text_index), add_special_tokens=False, verbose=False)[
                "input_ids"
            ]
            items = []
            for row, (messages, order) in zip(examples, orders, strict=True):
                ids, types, flags = model_input.pack_messages(
                    tokenizer,
                    messages,
                    [tokens[i] for i in order],
                    config["limit"],
                    config["mode"],
                )
                source = row["source"]
                stats[source].update(k for k, value in flags.items() if value)
                stats[source]["n"] += 1
                items.append(
                    dict(
                        ids=ids,
                        type_boundary=types.index(1),
                        target=row["target"],
                        source=source,
                        transition_type=row["transition_type"],
                        dialogue_group=row["dialogue_group"],
                        previous_dropped=flags["previous_dropped"],
                    )
                )
            writer.write_table(pa.Table.from_pylist(items, schema=TOKEN_SCHEMA))
    atomic_json(path.with_suffix(".json"), dict(stats))
    tmp.replace(path)
    return path


class TokenData:
    def __init__(self, path, source=None):
        filters = [("source", "=", source)] if source else None
        table = pq.read_table(path, filters=filters).combine_chunks()
        ids = table["ids"].chunk(0)
        self.values = ids.values.to_numpy(zero_copy_only=False)
        self.offset = ids.offsets.to_numpy(zero_copy_only=False)
        self.length = np.diff(self.offset)
        self.boundary = table["type_boundary"].to_numpy()
        self.target = np.asarray([x if x is not None else -1 for x in table["target"].to_pylist()])
        self.source = np.asarray(table["source"].to_pylist())
        self.transitions = np.asarray(table["transition_type"].to_pylist())
        self.dialogue_group = np.asarray(table["dialogue_group"].to_pylist())
        self.previous_dropped = table["previous_dropped"].to_numpy()

    def __len__(self):
        return len(self.target)
