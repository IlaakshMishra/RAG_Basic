"""RAGAS evaluation schemas."""

from __future__ import annotations

from typing import Dict, List

from pydantic import BaseModel, Field, model_validator


class EvaluateRequest(BaseModel):
    questions: List[str] = Field(..., min_length=1)
    answers: List[str] = Field(..., min_length=1)
    contexts: List[List[str]] = Field(
        ...,
        min_length=1,
        description="Retrieved chunks (texts) per question",
    )
    ground_truths: List[str] = Field(
        default_factory=list,
        description="Optional reference answers; required for context_recall",
    )

    @model_validator(mode="after")
    def _equal_lengths(self):
        n = len(self.questions)
        if not (len(self.answers) == len(self.contexts) == n):
            raise ValueError(
                "questions, answers, contexts must all have the same length"
            )
        if self.ground_truths and len(self.ground_truths) != n:
            raise ValueError("ground_truths length must match questions length")
        return self


class EvaluateResponse(BaseModel):
    scores: Dict[str, float]
    sample_count: int
    metrics_used: List[str]
