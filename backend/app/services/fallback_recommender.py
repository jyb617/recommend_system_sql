from __future__ import annotations

from app.models.schemas import (
    DebugScore,
    DebugTrace,
    ModelStatus,
    ProfileFeatures,
    RecommendationItem,
    RecommendationResponse,
)
from app.services.movielens_catalog_service import MovieLensCatalogService


class FallbackRecommender:
    def __init__(self, catalog: MovieLensCatalogService):
        self.catalog = catalog

    def recommend(
        self,
        top_k: int,
        model_status: ModelStatus,
        reasons: list[str],
        profile_features: ProfileFeatures | None = None,
        exclude_movie_ids: set[int] | None = None,
        input_algorithm_user_id: int | None = None,
    ) -> RecommendationResponse:
        genre_preferences = profile_features.genre_preferences if profile_features else []
        ranked = self.catalog.recommend_popular(
            top_k=top_k,
            exclude_movie_ids=exclude_movie_ids or set(),
            genre_preferences=genre_preferences,
        )
        total = max(len(ranked), 1)
        items: list[RecommendationItem] = []
        raw_scores: list[DebugScore] = []

        for idx, (media, score) in enumerate(ranked):
            rank_weight = 1.0 - (idx / total)
            confidence = round(max(0.45, min(0.65, 0.45 + rank_weight * 0.2)), 4)
            reason = "基于 MovieLens 高评分热门电影"
            if genre_preferences and any(g in media.genres for g in genre_preferences):
                reason = "基于类型偏好和 MovieLens 热门度"

            items.append(
                RecommendationItem(
                    id=media.id,
                    title=media.title,
                    year=media.year,
                    genres=media.genres,
                    original_movie_id=media.original_movie_id,
                    algorithm_item_id=media.algorithm_item_id,
                    score=round(float(score), 6),
                    confidence=confidence,
                    source="fallback",
                    reason=reason,
                )
            )
            raw_scores.append(
                DebugScore(
                    original_movie_id=media.original_movie_id,
                    title=media.title,
                    score=round(float(score), 6),
                    confidence=confidence,
                    mapped=True,
                )
            )

        trace = DebugTrace(
            source="fallback",
            start_type="fallback",
            reasons=reasons,
            input_algorithm_user_id=input_algorithm_user_id,
            filtered_seen_movie_ids=sorted(exclude_movie_ids or set()),
            raw_scores=raw_scores,
            extra={"genre_preferences": genre_preferences},
        )
        return RecommendationResponse(
            items=items,
            source="fallback",
            start_type="fallback",
            model_status=model_status,
            debug_trace=trace,
        )

