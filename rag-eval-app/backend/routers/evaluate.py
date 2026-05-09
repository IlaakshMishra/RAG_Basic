"""POST /evaluate — run RAGAS metrics on a batch of (q, a, contexts, gt)."""

from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException

from backend.models.evaluate import EvaluateRequest, EvaluateResponse
from backend.services import evaluator

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/evaluate", tags=["evaluate"])


@router.post("", response_model=EvaluateResponse)
async def evaluate_batch(req: EvaluateRequest) -> EvaluateResponse:
    try:
        result = await evaluator.run_evaluation(
            questions=req.questions,
            answers=req.answers,
            contexts=req.contexts,
            ground_truths=req.ground_truths,
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("ragas failure")
        raise HTTPException(status_code=500, detail=f"ragas error: {exc}") from exc

    return EvaluateResponse(**result)
