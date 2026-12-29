"""Append-only delta checkpoints. Only the coordinator writes to disk."""

import json
import logging
import os
from collections import Counter
from collections.abc import Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from itertools import islice
from pathlib import Path
from typing import TextIO

from .annotation import AnnotationError, Annotator
from .corpus import Dialogue, Job
from .schema import SHIFT

Key = tuple[str, int]
log = logging.getLogger(__name__)


def successes(paths: Iterable[Path], source: str) -> dict[Key, dict]:
    result = {}
    for path in paths:
        with path.open(encoding="utf-8") as file:
            for n, line in enumerate(file, 1):
                row = json.loads(line)
                if row["source"] != source or row["status"] != "ok":
                    continue
                key = row["dialogue_id"], row["message_index"]
                label = row["transition_type"]
                if (
                    label not in SHIFT
                    or row["shift"] != SHIFT[label]
                    or (row["shift"] is not None and type(row["shift"]) is not int)
                    or not key[0].startswith(source + ":")
                    or (row["user_turn"] == 1 and label != "START")
                ):
                    raise ValueError(f"Invalid annotation at {path}:{n}")
                if key in result and result[key] != row:
                    raise ValueError(f"Conflicting successes for {key}")
                result[key] = row
    return result


def pending(
    dialogues: Iterable[Dialogue],
    base: dict[Key, dict],
    delta: dict[Key, dict],
    annotator: Annotator | None,
) -> Iterator[Job]:
    for dialogue in dialogues:
        for job in dialogue.jobs():
            row = delta.get(job.key) or base.get(job.key)
            if row:
                if job.user_turn != row["user_turn"]:
                    raise ValueError(f"Turn mismatch at {job.key}")
                if annotator and job.key in delta and row["cache_key"] != annotator.cache_key(job):
                    raise ValueError(
                        "Different input, prompt or model. Use a separate output file."
                    )
            elif job.valid_prefix:
                yield job


def run(jobs: Iterable[Job], annotator: Annotator, output: TextIO, workers: int) -> Counter:
    if workers < 1:
        raise ValueError("workers must be positive")
    queue = iter(jobs)
    counts = Counter()
    failures = 0

    def record(row: dict) -> None:
        nonlocal failures
        output.write(json.dumps(row, ensure_ascii=False) + "\n")
        output.flush()
        # A burst of failed TCP handshakes can arrive together on a busy pool.
        # Let the other workers finish before opening the circuit.
        failures = 0 if row["status"] == "ok" else failures + 1
        counts[row["status"]] += 1
        if counts.total() % 250 == 0:
            log.info("Saved %s", dict(counts))

    with ThreadPoolExecutor(max_workers=workers) as pool:
        active = {pool.submit(annotator.annotate, j) for j in islice(queue, workers)}
        while active:
            done, active = wait(active, return_when=FIRST_COMPLETED)
            errors = []
            for future in done:
                try:
                    row = future.result()
                    record(row)
                    threshold = max(5, workers) if row["status"] == "network_error" else 5
                    if failures >= threshold:
                        errors.append(
                            AnnotationError("Too many consecutive unusable answers, stopping batch")
                        )
                except AnnotationError as exc:
                    errors.append(exc)
            if errors:
                # Persist successful in-flight requests so a resume won't buy them again.
                for future in active:
                    if not future.cancel() and future.exception() is None:
                        record(future.result())
                raise errors[0]
            active.update(pool.submit(annotator.annotate, j) for j in islice(queue, len(done)))
    return counts


def annotate_corpus(
    dialogues: Iterable[Dialogue],
    source: str,
    annotator: Annotator | None,
    output: Path,
    *,
    base: Path | None = None,
    limit: int | None = None,
    workers: int = 4,
    dry_run: bool = False,
) -> Counter:
    if base and base.resolve() == output.resolve():
        raise ValueError("Output must be separate from the original checkpoint")
    if limit is not None and limit < 1:
        raise ValueError("limit must be positive")
    original = successes([base], source) if base else {}
    if dry_run:
        delta = successes([output], source) if output.exists() else {}
        jobs = islice(pending(dialogues, original, delta, annotator), limit)
        return Counter(pending=sum(1 for _ in jobs))
    if annotator is None:
        raise ValueError("Configure an annotator for live requests")
    output.parent.mkdir(exist_ok=True, parents=True)
    with output.open("a+", encoding="utf-8") as file:
        if os.name == "posix":
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        delta = successes([output], source)
        if delta.keys() & original.keys():
            raise ValueError("Output overlaps the original successes")
        jobs = islice(pending(dialogues, original, delta, annotator), limit)
        # Imported JSONL may have a complete final object but no line terminator.
        if output.stat().st_size:
            with output.open("rb") as raw:
                raw.seek(-1, os.SEEK_END)
                if raw.read(1) != b"\n":
                    file.write("\n")
        return run(jobs, annotator, file, workers)
