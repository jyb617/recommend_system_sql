from __future__ import annotations

from fastapi import APIRouter

from app.models.schemas import MediaItem, Passenger
from app.services.container import get_catalog_service, get_recommender


router = APIRouter(prefix="/api", tags=["catalog"])


@router.get("/passengers", response_model=list[Passenger])
def list_passengers() -> list[Passenger]:
    return get_recommender().list_passengers(sample_size=10)


@router.get("/catalog/media", response_model=list[MediaItem])
def list_media() -> list[MediaItem]:
    return get_catalog_service().list_media()
