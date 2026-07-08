from __future__ import annotations

from fastapi import APIRouter, Query

from app.models.schemas import (
    FallbackDatasetStatus,
    FallbackEvaluationResponse,
    FoodDiner,
    FoodItem,
    FoodRecommendationResponse,
)
from app.services.container import get_food_recommender


router = APIRouter(prefix="/api/food", tags=["food"])


@router.get("/diners", response_model=list[FoodDiner])
def list_diners() -> list[FoodDiner]:
    return get_food_recommender().list_diners()


@router.get("/catalog", response_model=list[FoodItem])
def list_food() -> list[FoodItem]:
    return get_food_recommender().list_food()


@router.get("/status", response_model=FallbackDatasetStatus)
def food_status() -> FallbackDatasetStatus:
    return get_food_recommender().status()


@router.get("/debug/evaluate-sample", response_model=FallbackEvaluationResponse)
def evaluate_food_sample(
    sample_size: int = Query(default=20, ge=1, le=100),
    top_k: int = Query(default=10, ge=1, le=20),
    result_size: int = Query(default=5, ge=1, le=30),
) -> FallbackEvaluationResponse:
    return get_food_recommender().evaluate_sample(sample_size=sample_size, top_k=top_k, result_size=result_size)


@router.post("/recommendations/{diner_id}", response_model=FoodRecommendationResponse)
def recommend_food(
    diner_id: str,
    top_k: int = Query(default=10, ge=1, le=50),
) -> FoodRecommendationResponse:
    return get_food_recommender().recommend_for_diner(diner_id, top_k=top_k)
