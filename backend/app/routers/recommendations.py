from __future__ import annotations

from fastapi import APIRouter, Query

from app.models.schemas import InferenceRequest, RecommendationResponse
from app.services.container import get_recommender


router = APIRouter(prefix="/api/recommendations", tags=["recommendations"])


@router.post("/infer", response_model=RecommendationResponse)
def infer(request: InferenceRequest) -> RecommendationResponse:
    return get_recommender().infer(request)


@router.post("/{passenger_id}", response_model=RecommendationResponse)
def recommend_for_passenger(
    passenger_id: str,
    top_k: int = Query(default=10, ge=1, le=50),
) -> RecommendationResponse:
    return get_recommender().recommend_for_passenger(passenger_id, top_k=top_k)

