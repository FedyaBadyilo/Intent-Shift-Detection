"""Read the pinned RussianMultiWOZ and WildChat RU layouts without metadata from future turns."""

import hashlib
import json
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Source = Literal["multiwoz", "wildchat"]


@dataclass(frozen=True, slots=True)
class Message:
    role: str
    content: str


@dataclass(frozen=True, slots=True)
class Job:
    dialogue_id: str
    message_index: int
    user_turn: int
    messages: tuple[Message, ...]
    valid_prefix: bool = True

    @property
    def key(self) -> tuple[str, int]:
        return self.dialogue_id, self.message_index

    @property
    def source(self) -> str:
        return self.dialogue_id.split(":", 1)[0]

    def text(self) -> str:
        return json.dumps(
            [{"role": m.role, "content": m.content} for m in self.messages], ensure_ascii=False
        )


@dataclass(frozen=True, slots=True)
class Dialogue:
    dialogue_id: str
    split: str | None
    messages: tuple[Message, ...]

    def jobs(self) -> Iterator[Job]:
        # Preserve the legacy message_index after removing empty messages.
        history: list[Message] = []
        valid = True
        turn = 0
        for message in self.messages:
            if not message.content or message.role not in ("user", "assistant"):
                valid = False
                continue
            if history and history[-1].role == message.role:
                valid = False
            history.append(message)
            if message.role == "user":
                turn += 1
                yield Job(self.dialogue_id, len(history) - 1, turn, tuple(history), valid)

    def fingerprint(self) -> str:
        normalized = [
            (m.role, " ".join(unicodedata.normalize("NFKC", m.content).split()).casefold())
            for m in self.messages
            if m.content
        ]
        return hashlib.sha256(json.dumps(normalized, ensure_ascii=False).encode()).hexdigest()


def multiwoz(root: Path) -> Iterator[Dialogue]:
    files = sorted(root.rglob("*dialogues*ru.json"))
    if not files:
        raise FileNotFoundError("Expected RussianMultiWOZ *dialogues*ru.json")
    seen = set()
    for path in files:
        split = path.name.split("_")[0]
        if split not in {"train", "dev", "test"}:
            raise ValueError(f"Unknown split in {path.name}")
        for obj in json.loads(path.read_text(encoding="utf-8-sig")):
            key = "multiwoz:" + obj["dialogue_id"]
            if key in seen:
                raise ValueError(f"Duplicate source ID {key}")
            seen.add(key)
            yield Dialogue(
                key,
                split,
                tuple(
                    Message(
                        {"USER": "user", "SYSTEM": "assistant"}.get(t["speaker"], "unknown"),
                        (t["utterance"] or "").strip(),
                    )
                    for t in obj["turns"]
                ),
            )


def wildchat(root: Path) -> Iterator[Dialogue]:
    import pyarrow.parquet as pq

    files = sorted(root.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError("Expected WildChat parquet shards")
    seen = set()
    index = 0
    columns = [
        "conversation_hash",
        "conversation.list.element.content",
        "conversation.list.element.role",
    ]
    for path in files:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256, columns=columns):
            for row in batch.to_pylist():
                key = "wildchat:" + row["conversation_hash"]
                if key in seen:
                    key += f"#{index}"
                seen.add(key)
                index += 1
                yield Dialogue(
                    key,
                    None,
                    tuple(
                        Message(m["role"], (m["content"] or "").strip())
                        for m in row["conversation"]
                        if m["role"] not in ("system", "tool")
                    ),
                )
