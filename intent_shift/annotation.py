"""One independently validated request per user turn."""

import hashlib
import json
import logging
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx

from .corpus import Job
from .prompt import PROMPT, VERSION
from .schema import Annotation

log = logging.getLogger(__name__)
MAX_TOKENS = 1024


class AnnotationError(RuntimeError):
    """Stop the batch without logging credentials, input texts or raw responses."""


@dataclass(frozen=True)
class Annotator:
    client: httpx.Client
    model: str
    base_url: str
    retry_invalid: bool = False
    reasoning_effort: str | None = None
    max_input_chars: int = 60_000

    def __post_init__(self) -> None:
        url = httpx.URL(self.base_url)
        if (
            not (url.host and url.scheme in {"http", "https"})
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError("Expected an HTTP(S) API base URL without credentials or query")
        if not self.model.strip():
            raise ValueError("A model ID is required")

    @property
    def endpoint(self) -> str:
        return self.base_url.rstrip("/") + "/chat/completions"

    def payload(self, job: Job) -> dict[str, Any]:
        return {
            "model": self.model,
            "temperature": 0,
            "max_tokens": MAX_TOKENS,
            "response_format": {"type": "json_object"},
            "messages": [{"role": "user", "content": PROMPT + job.text()}],
            **({"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}),
        }

    def format_retry(self, job: Job) -> dict[str, Any]:
        """Restate the schema when a deterministic answer failed validation."""
        hint = f"Номер пользовательского хода: {job.user_turn}. "
        if job.user_turn == 1:
            hint += (
                "В истории пока ровно одна реплика, даже если она начинается со слов благодарности. "
                "Обязательно transition_type=START, shift=null, previous_intent=null, "
                "context_relevant=null. "
            )
        hint += (
            "Соблюдай все поля и допустимые значения. При смешении тем проверь правила "
            "для domain. shift — целое 0, 1 или null. Ответ должен быть валидным JSON.\n"
        )
        payload = self.payload(job)
        payload["messages"][0]["content"] = hint + PROMPT + job.text()
        return payload

    def cache_key(self, job: Job) -> str:
        data = json.dumps([self.endpoint, VERSION, job.key, self.payload(job)], ensure_ascii=False)
        return hashlib.sha256(data.encode()).hexdigest()

    def annotate(self, job: Job) -> dict[str, Any]:
        if not job.valid_prefix or not job.messages or job.messages[-1].role != "user":
            raise ValueError(f"Invalid prefix for {job.key}")
        payload = self.format_retry(job) if self.retry_invalid else self.payload(job)
        meta = dict(
            dialogue_id=job.dialogue_id,
            source=job.source,
            user_turn=job.user_turn,
            message_index=job.message_index,
            cache_key=self.cache_key(job),
            model=self.model,
            prompt_version=VERSION,
        )
        if self.retry_invalid:
            meta["format_retry"] = True
        if len(job.text()) > self.max_input_chars:
            return dict(meta, status="too_long", attempts=0)
        started = time.monotonic()
        total_cost = 0.0
        for attempt in range(1, 7):
            delay = 2 ** (attempt - 1) + random.random()
            try:
                response = self.client.post(self.endpoint, json=payload)
            except httpx.TransportError:
                status = "network_error"
            else:
                code = response.status_code
                if code in {408, 429, 500, 502, 503, 504}:
                    status = f"HTTP_{code}"
                    retry = response.headers.get("Retry-After", "")
                    if retry.isdigit():
                        delay = max(delay, int(retry))
                elif code != 200:
                    raise AnnotationError(f"HTTP {code}, stopped at {job.key}")
                else:
                    try:
                        body = response.json()
                        if "error" in body:
                            raise AnnotationError(f"API error at {job.key}")
                        usage = body.get("usage") or {}
                        total_cost += float(usage.get("cost") or 0)
                        choice = body["choices"][0]
                        if choice.get("finish_reason") != "stop":
                            raise ValueError("Incomplete output")
                        answer = Annotation.model_validate_json(choice["message"]["content"])
                        answer.check_turn(job.user_turn)
                        return dict(
                            meta,
                            **answer.model_dump(),
                            status="ok",
                            attempts=attempt,
                            latency_s=round(time.monotonic() - started, 3),
                            prompt_tokens=usage.get("prompt_tokens"),
                            completion_tokens=usage.get("completion_tokens"),
                            cost=usage.get("cost"),
                            reported_cost=round(total_cost, 10),
                        )
                    except (ValueError, KeyError, TypeError, IndexError, AttributeError):
                        status = "invalid_response"
                        payload = self.format_retry(job)
                        meta["format_retry"] = True
            if status == "invalid_response" and attempt >= 4:
                break
            if attempt < 6:
                if attempt >= 3:
                    log.warning("Retry %s after %s at %s", attempt, status, job.key)
                time.sleep(delay)
        return dict(
            meta,
            status=status,
            attempts=attempt,
            reported_cost=round(total_cost, 10),
            latency_s=round(time.monotonic() - started, 3),
        )
