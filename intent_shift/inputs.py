"""Join annotation-only splits with local source messages, checking every input."""

import hashlib
import json
from collections.abc import Iterable, Iterator

from .corpus import Dialogue, Job


def prefixes(dialogue: Dialogue) -> Iterator[tuple[Job, str]]:
    """Include every message through the current user, even for unlabelled turns."""
    digest = hashlib.sha256()
    start = 0
    for job in dialogue.jobs():
        for m in job.messages[start:]:
            digest.update(json.dumps([m.role, m.content], ensure_ascii=False).encode())
        start = len(job.messages)
        yield job, digest.hexdigest()


def attach_inputs(
    dialogues: Iterable[Dialogue], annotations: Iterable[dict]
) -> Iterator[tuple[Job, dict]]:
    """Match one release subset in source order. Exhaust the iterator to check coverage."""
    pending = {}
    ids = set()
    for row in annotations:
        key = row["dialogue_id"], row["message_index"]
        if key in pending:
            raise ValueError(f"Duplicate annotation: {key}")
        pending[key] = row
        ids.add(row["dialogue_id"])
    for dialogue in dialogues:
        if dialogue.dialogue_id not in ids:
            continue
        for job, digest in prefixes(dialogue):
            row = pending.pop(job.key, None)
            if row is None:
                continue
            if (
                not job.valid_prefix
                or digest != row["input_group"]
                or job.user_turn != row["user_turn"]
            ):
                raise ValueError(f"Source input mismatch: {job.key}")
            yield job, row
    if pending:
        raise ValueError(f"Missing source inputs: {len(pending)}, first: {next(iter(pending))}")
