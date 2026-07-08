from __future__ import annotations

from functools import lru_cache

from app.core.config import get_settings
from app.services.fallback_recommender import FallbackRecommender
from app.services.food_recommender import FoodRecommender
from app.services.lightgcn_recommender import LightGCNRecommender
from app.services.music_recommender import MusicRecommender
from app.services.movielens_catalog_service import MovieLensCatalogService
from app.services.passenger_service import PassengerService


@lru_cache(maxsize=1)
def get_catalog_service():
    settings = get_settings()
    if settings.use_db:
        from app.services.mysql_catalog_service import MySQLCatalogService

        return MySQLCatalogService(settings.movielens_data_dir, settings.backend_data_dir)
    return MovieLensCatalogService(settings.movielens_data_dir, settings.backend_data_dir)


@lru_cache(maxsize=1)
def get_passenger_service():
    settings = get_settings()
    if settings.use_db:
        from app.services.mysql_passenger_service import MySQLPassengerService

        return MySQLPassengerService(settings.backend_data_dir / "passengers.json")
    return PassengerService(settings.backend_data_dir / "passengers.json")


@lru_cache(maxsize=1)
def get_recommender() -> LightGCNRecommender:
    settings = get_settings()
    catalog = get_catalog_service()
    passenger_service = get_passenger_service()
    fallback = FallbackRecommender(catalog)
    return LightGCNRecommender(settings, catalog, passenger_service, fallback)


@lru_cache(maxsize=1)
def get_food_recommender() -> FoodRecommender:
    settings = get_settings()
    return FoodRecommender(settings.backend_data_dir, settings.food_dataset_dir, settings.food_lightgcn_model_path)


@lru_cache(maxsize=1)
def get_music_recommender() -> MusicRecommender:
    settings = get_settings()
    return MusicRecommender(settings.backend_data_dir, settings.music_dataset_dir, settings.music_lightgcn_model_path)
