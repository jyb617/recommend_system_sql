from __future__ import annotations

from fastapi import APIRouter, Query

from app.models.schemas import (
    FallbackDatasetStatus,
    FallbackEvaluationResponse,
    MusicItem,
    MusicListener,
    MusicRecommendationResponse,
)
from app.services.container import get_music_recommender


router = APIRouter(prefix="/api/music", tags=["music"])


@router.get("/listeners", response_model=list[MusicListener])
def list_listeners() -> list[MusicListener]:
    return get_music_recommender().list_listeners()


@router.get("/catalog", response_model=list[MusicItem])
def list_music() -> list[MusicItem]:
    return get_music_recommender().list_music()


@router.get("/status", response_model=FallbackDatasetStatus)
def music_status() -> FallbackDatasetStatus:
    return get_music_recommender().status()


@router.get("/debug/evaluate-sample", response_model=FallbackEvaluationResponse)
def evaluate_music_sample(
    sample_size: int = Query(default=20, ge=1, le=100),
    top_k: int = Query(default=10, ge=1, le=20),
    result_size: int = Query(default=5, ge=1, le=30),
) -> FallbackEvaluationResponse:
    return get_music_recommender().evaluate_sample(sample_size=sample_size, top_k=top_k, result_size=result_size)


@router.post("/recommendations/{listener_id}", response_model=MusicRecommendationResponse)
def recommend_music(
    listener_id: str,
    top_k: int = Query(default=10, ge=1, le=50),
) -> MusicRecommendationResponse:
    return get_music_recommender().recommend_for_listener(listener_id, top_k=top_k)
