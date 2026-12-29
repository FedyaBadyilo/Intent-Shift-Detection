import argparse
import logging
import os
from pathlib import Path

import httpx
from dotenv import load_dotenv

from .annotation import AnnotationError, Annotator
from .batch import annotate_corpus
from .corpus import multiwoz


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Resume RussianMultiWOZ annotations via OpenAI-compatible Chat Completions"
    )
    parser.add_argument("--multiwoz", type=Path, required=True)
    parser.add_argument("--base", type=Path, help="Previous successful annotations")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", help="OpenAI-compatible API root, including the version")
    parser.add_argument("--reasoning-effort", help="Optional Chat Completions reasoning_effort")
    parser.add_argument("--model")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int)
    parser.add_argument(
        "--live", action="store_true", help="Send paid requests (default is a dry run)"
    )
    parser.add_argument(
        "--http2",
        action="store_true",
        help="Reuse a multiplexed connection (requires httpx[http2])",
    )
    parser.add_argument(
        "--retry-invalid",
        action="store_true",
        help="Include turn and schema reminders on the first attempt for remaining jobs",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(message)s")
    logging.getLogger("intent_shift").setLevel(logging.INFO)
    load_dotenv(".env")
    base_url = args.base_url or os.getenv("OPENAI_BASE_URL")
    model = args.model or os.getenv("OPENAI_MODEL")
    if args.live and not (base_url and model and os.getenv("OPENAI_API_KEY")):
        parser.error(
            "Live runs require OPENAI_API_KEY, OPENAI_BASE_URL and OPENAI_MODEL or CLI equivalents"
        )
    headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]} if args.live else {}
    with httpx.Client(
        headers=headers,
        http2=args.http2,
        timeout=httpx.Timeout(35, connect=8),
        limits=httpx.Limits(
            max_connections=args.workers,
            max_keepalive_connections=args.workers,
            keepalive_expiry=40,
        ),
    ) as client:
        try:
            result = annotate_corpus(
                multiwoz(args.multiwoz),
                "multiwoz",
                Annotator(
                    client,
                    model,
                    base_url,
                    retry_invalid=args.retry_invalid,
                    reasoning_effort=args.reasoning_effort,
                )
                if model and base_url
                else None,
                args.output,
                base=args.base,
                workers=args.workers,
                limit=args.limit,
                dry_run=not args.live,
            )
        except AnnotationError as exc:
            parser.exit(1, f"{exc}\n")
        print(dict(result))


if __name__ == "__main__":
    main()
