from __future__ import annotations

from fastapi import APIRouter, Query

from app.models.schemas import (
    DebugTrace,
    EvaluationBatchResponse,
    EvaluationResponse,
    TrainingMetricsResponse,
)
from app.services.container import get_recommender


router = APIRouter(prefix="/api/debug", tags=["debug"])


@router.get("/recommender/{passenger_id}", response_model=DebugTrace)
def debug_recommender(
    passenger_id: str,
    top_k: int = Query(default=10, ge=1, le=50),
) -> DebugTrace:
    return get_recommender().recommend_for_passenger(passenger_id, top_k=top_k).debug_trace


@router.get("/evaluate/{passenger_id}", response_model=EvaluationResponse)
def evaluate_recommender(
    passenger_id: str,
    top_k: int = Query(default=10, ge=1, le=50),
) -> EvaluationResponse:
    return get_recommender().evaluate_for_passenger(passenger_id, top_k=top_k)


@router.get("/evaluate-sample", response_model=EvaluationBatchResponse)
def evaluate_sample(
    sample_size: int = Query(default=20, ge=1, le=100),
    top_k: int = Query(default=10, ge=1, le=50),
    result_size: int = Query(default=5, ge=1, le=30),
) -> EvaluationBatchResponse:
    return get_recommender().evaluate_passenger_sample(
        sample_size=sample_size,
        top_k=top_k,
        result_size=result_size,
    )


@router.get("/training-metrics", response_model=TrainingMetricsResponse)
def training_metrics() -> TrainingMetricsResponse:
    return get_recommender().training_metrics()
