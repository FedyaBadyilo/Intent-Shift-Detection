"""The annotation taxonomy and its separate binary projection."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

SHIFT = {
    **dict.fromkeys(("CONTINUE", "CLARIFY", "REFINE", "CORRECT", "RETRY"), 0),
    **dict.fromkeys(("NEW_RELATED", "NEW_UNRELATED", "ADD_GOAL", "RETURN"), 1),
    **dict.fromkeys(("START", "SOCIAL", "CANCEL", "AMBIGUOUS"), None),
}
Domain = Literal[
    "programming_it",
    "finance",
    "shopping_support",
    "telecom",
    "travel_transport",
    "health",
    "education",
    "writing_creative",
    "work_business",
    "legal_government",
    "everyday",
    "entertainment",
    "other",
    "mixed",
    "unknown",
]


def binary_target(label: str) -> int | None:
    if label in ("CANCEL", "SOCIAL"):
        return 0
    return SHIFT[label]


class Annotation(BaseModel):
    model_config = ConfigDict(strict=True, str_strip_whitespace=True)

    transition_type: str
    shift: int | None
    previous_intent: str | None
    current_intent: str | None
    domain: Domain
    context_relevant: bool | None
    reason: str = Field(min_length=1)

    @model_validator(mode="after")
    def check_shift(self) -> Self:
        if self.transition_type not in SHIFT or SHIFT[self.transition_type] != self.shift:
            raise ValueError("Invalid transition or inconsistent shift")
        return self

    def check_turn(self, user_turn: int) -> None:
        if user_turn == 1 and (
            self.transition_type != "START" or self.context_relevant is not None
        ):
            raise ValueError("First turn must be START with no previous context")
