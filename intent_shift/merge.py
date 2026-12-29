"""Combine annotation logs without replacing any successful legacy label."""

import argparse
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .batch import successes


def merge(paths: list[Path], output: Path, source: str) -> int:
    if output.resolve() in {path.resolve() for path in paths}:
        raise ValueError("Keep the original checkpoint")
    labels = successes(paths, source)
    if not labels:
        raise ValueError("No matching successful annotations")
    output.parent.mkdir(exist_ok=True, parents=True)
    with NamedTemporaryFile(mode="w", dir=output.parent, encoding="utf-8", delete=False) as tmp:
        path = Path(tmp.name)
        for key in sorted(labels):
            tmp.write(json.dumps(labels[key], ensure_ascii=False) + "\n")
    path.replace(output)
    return len(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--source", choices=["multiwoz", "wildchat"], default="multiwoz")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print("Successful annotations:", merge(args.paths, args.output, args.source))


if __name__ == "__main__":
    main()
