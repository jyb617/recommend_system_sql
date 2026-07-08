from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

from sqlalchemy import func, select

from app.db.models import MediaItemRow, UserRatingRow
from app.db.session import get_session_factory
from app.models.schemas import MediaItem


class MySQLCatalogService:
    """MySQL 版本的目录服务。

    保持与 MovieLensCatalogService 相同的主要方法，便于原来的路由和推荐器继续使用。
    """

    def __init__(self, movielens_data_dir: Path | None = None, backend_data_dir: Path | None = None):
        self.movielens_data_dir = movielens_data_dir
        self.backend_data_dir = backend_data_dir
        self._items: list[MediaItem] | None = None
        self._by_movie_id: dict[int, MediaItem] = {}
        self._popularity: dict[int, float] | None = None

    def raw_data_exists(self) -> bool:
        session_factory = get_session_factory()
        with session_factory() as session:
            media_count = session.scalar(select(func.count()).select_from(MediaItemRow)) or 0
            rating_count = session.scalar(select(func.count()).select_from(UserRatingRow)) or 0
        return media_count > 0 and rating_count > 0

    def list_media(self) -> list[MediaItem]:
        if self._items is None:
            session_factory = get_session_factory()
            with session_factory() as session:
                rows = session.scalars(select(MediaItemRow).order_by(MediaItemRow.original_movie_id)).all()
            self._items = [self._to_schema(row) for row in rows]
            self._by_movie_id = {item.original_movie_id: item for item in self._items}
        return self._items

    def get_by_movie_id(self, movie_id: int) -> MediaItem | None:
        if self._items is None:
            self.list_media()
        return self._by_movie_id.get(int(movie_id))

    def recommend_popular(
        self,
        top_k: int,
        exclude_movie_ids: set[int] | None = None,
        genre_preferences: list[str] | None = None,
    ) -> list[tuple[MediaItem, float]]:
        exclude_movie_ids = exclude_movie_ids or set()
        preferred = {g.lower() for g in (genre_preferences or [])}
        popularity = self._load_popularity()
        scored: list[tuple[MediaItem, float]] = []

        for item in self.list_media():
            if item.original_movie_id in exclude_movie_ids:
                continue
            score = popularity.get(item.original_movie_id, 0.0)
            if preferred:
                matches = sum(1 for genre in item.genres if genre.lower() in preferred)
                score += matches * 1.5
            scored.append((item, score))

        scored.sort(key=lambda pair: (pair[1], pair[0].year or 0, pair[0].title), reverse=True)
        return scored[:top_k]

    def _load_popularity(self) -> dict[int, float]:
        if self._popularity is not None:
            return self._popularity

        session_factory = get_session_factory()
        with session_factory() as session:
            rows = session.execute(
                select(
                    UserRatingRow.original_movie_id,
                    func.count(UserRatingRow.id),
                    func.avg(UserRatingRow.rating),
                ).group_by(UserRatingRow.original_movie_id)
            ).all()

        popularity: dict[int, float] = {}
        for movie_id, count, avg_rating in rows:
            popularity[int(movie_id)] = float(avg_rating or 0.0) * math.log1p(int(count or 0))
        self._popularity = popularity
        return popularity

    @staticmethod
    def _to_schema(row: MediaItemRow) -> MediaItem:
        return MediaItem(
            id=row.media_code,
            title=row.title,
            year=row.release_year,
            genres=row.genres_json or [],
            original_movie_id=row.original_movie_id,
            algorithm_item_id=row.algorithm_item_id,
        )
