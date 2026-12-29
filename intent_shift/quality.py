"""Language is a dialogue-level diagnostic. Structure is checked per prefix."""

import re
from functools import lru_cache

from langdetect import DetectorFactory, LangDetectException, detect_langs

from .corpus import Dialogue

DetectorFactory.seed = 42
_CODE = re.compile(
    r"```.*?(?:```|\Z)|`[^`\n]+`|https?://\S+|"
    r"^\s*(?:from \S+ import |import |def |class |#include |at \S+\(|"
    r'Traceback \(|File ".+", line |(?:const|let|var) \w+\s*=|[a-zA-Z]+Error:).*?$',
    re.MULTILINE | re.DOTALL,
)


@lru_cache(maxsize=4096)
def detect(text: str) -> str:
    letters = " ".join(re.findall(r"[^\W\d_]+", text))
    if sum(c.isalpha() for c in letters) < 20:
        return "unknown"
    try:
        best = detect_langs(letters)[0]
    except LangDetectException:
        return "unknown"
    return best.lang if best.prob >= 0.8 else "unknown"


def language(dialogue: Dialogue) -> str | None:
    if dialogue.dialogue_id.startswith("multiwoz:"):
        return None
    cleaned = " ".join(_CODE.sub(" ", m.content) for m in dialogue.messages if m.role == "user")
    return detect(cleaned)
