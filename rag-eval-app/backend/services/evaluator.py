"""RAGAS evaluation runner.

Compatible with RAGAS 0.2.x. We expose four canonical metrics and let
the API layer stay thin.

Notes
-----
* In RAGAS 0.2, `evaluate(...)` no longer auto-wraps raw LangChain LLMs;
  the explicit `LangchainLLMWrapper` / `LangchainEmbeddingsWrapper` is
  required.
* We use `result.to_pandas()` for score extraction — it works across
  RAGAS 0.1 and 0.2 and naturally handles per-sample NaNs.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Dict, List

from datasets import Dataset
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from backend.config import get_settings

logger = logging.getLogger(__name__)


def _build_dataset(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
) -> Dataset:
    payload: Dict[str, List[Any]] = {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
    }
    if ground_truths:
        # RAGAS 0.2 prefers `reference`; legacy `ground_truth` still works
        payload["reference"] = ground_truths
        payload["ground_truth"] = ground_truths
    return Dataset.from_dict(payload)


def _select_metrics(has_ground_truth: bool):
    from ragas.metrics import (  # local import keeps cold-start cheap
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    metrics = [faithfulness, answer_relevancy, context_precision]
    if has_ground_truth:
        metrics.append(context_recall)
    return metrics


def _extract_scores(result, metrics) -> Dict[str, float]:
    """Pull mean per-metric scores out of a RAGAS result, version-agnostic."""
    out: Dict[str, float] = {}

    df = None
    try:
        df = result.to_pandas()
    except Exception:  # noqa: BLE001
        df = None

    if df is not None:
        for m in metrics:
            name = getattr(m, "name", None) or m.__class__.__name__
            if name in df.columns:
                col = df[name].dropna()
                if not col.empty:
                    out[name] = float(col.mean())

    if not out and hasattr(result, "scores"):
        # ragas 0.2 fallback: result.scores is List[Dict[str, float]]
        scores_list = result.scores or []
        if scores_list and isinstance(scores_list, list):
            sums: Dict[str, float] = {}
            counts: Dict[str, int] = {}
            for sample in scores_list:
                if not isinstance(sample, dict):
                    continue
                for k, v in sample.items():
                    try:
                        f = float(v)
                    except (TypeError, ValueError):
                        continue
                    if f != f:  # NaN
                        continue
                    sums[k] = sums.get(k, 0.0) + f
                    counts[k] = counts.get(k, 0) + 1
            out = {k: sums[k] / counts[k] for k in sums if counts[k] > 0}

    if not out:
        # ragas 0.1 fallback: result is dict-like
        try:
            for k, v in dict(result).items():
                f = float(v)
                if f == f:
                    out[str(k)] = f
        except Exception:  # noqa: BLE001
            pass

    return out


def _run_sync(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
) -> Dict[str, Any]:
    from ragas import evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    cfg = get_settings()
    has_gt = bool(ground_truths and any(g.strip() for g in ground_truths))
    metrics = _select_metrics(has_gt)

    base_llm = ChatOpenAI(
        model=cfg.OPENAI_CHAT_MODEL,
        api_key=cfg.OPENAI_API_KEY,
        temperature=0.0,
    )
    base_embeddings = OpenAIEmbeddings(
        model="text-embedding-3-small",
        api_key=cfg.OPENAI_API_KEY,
    )
    llm = LangchainLLMWrapper(base_llm)
    embeddings = LangchainEmbeddingsWrapper(base_embeddings)

    dataset = _build_dataset(
        questions, answers, contexts, ground_truths if has_gt else []
    )

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        llm=llm,
        embeddings=embeddings,
        raise_exceptions=False,
        show_progress=False,
    )

    scores = _extract_scores(result, metrics)

    return {
        "scores": scores,
        "sample_count": len(questions),
        "metrics_used": [getattr(m, "name", m.__class__.__name__) for m in metrics],
    }


async def run_evaluation(
    questions: List[str],
    answers: List[str],
    contexts: List[List[str]],
    ground_truths: List[str],
) -> Dict[str, Any]:
    return await asyncio.to_thread(
        _run_sync, questions, answers, contexts, ground_truths
    )
