from __future__ import annotations

import json
import math
import re
from collections import defaultdict
from pathlib import Path

from app.models.schemas import MediaItem


TITLE_YEAR_RE = re.compile(r"^(?P<title>.*)\s+\((?P<year>\d{4})\)$")


class MovieLensCatalogService:
    def __init__(self, movielens_data_dir: Path, backend_data_dir: Path):
        self.movielens_data_dir = movielens_data_dir
        self.backend_data_dir = backend_data_dir
        self.movies_path = movielens_data_dir / "movies.dat"
        self.ratings_path = movielens_data_dir / "ratings.dat"
        self.media_items_path = backend_data_dir / "media_items.json"
        self._items: list[MediaItem] | None = None
        self._by_movie_id: dict[int, MediaItem] = {}
        self._popularity: dict[int, float] | None = None

    def raw_data_exists(self) -> bool:
        return self.movies_path.exists() and self.ratings_path.exists()

    def list_media(self) -> list[MediaItem]:
        if self._items is None:
            self._items = self._load_movies()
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

    def _load_movies(self) -> list[MediaItem]:
        cached = self._load_cached_media_items()
        if cached:
            return cached

        items: list[MediaItem] = []
        if not self.movies_path.exists():
            return items

        with self.movies_path.open("r", encoding="latin-1") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                movie_id_raw, title_raw, genres_raw = line.split("::", 2)
                movie_id = int(movie_id_raw)
                title, year = self._parse_title_year(title_raw)
                genres = [g for g in genres_raw.split("|") if g]
                items.append(
                    MediaItem(
                        id=f"movie-{movie_id}",
                        title=title,
                        year=year,
                        genres=genres,
                        original_movie_id=movie_id,
                    )
                )
        return items

    def _load_cached_media_items(self) -> list[MediaItem]:
        if not self.media_items_path.exists():
            return []
        try:
            data = json.loads(self.media_items_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return []
        if not isinstance(data, list) or not data:
            return []
        return [MediaItem(**item) for item in data]

    def _load_popularity(self) -> dict[int, float]:
        if self._popularity is not None:
            return self._popularity

        count_by_movie: dict[int, int] = defaultdict(int)
        sum_by_movie: dict[int, float] = defaultdict(float)
        if self.ratings_path.exists():
            with self.ratings_path.open("r", encoding="latin-1") as f:
                for line in f:
                    parts = line.strip().split("::")
                    if len(parts) < 3:
                        continue
                    movie_id = int(parts[1])
                    rating = float(parts[2])
                    count_by_movie[movie_id] += 1
                    sum_by_movie[movie_id] += rating

        popularity: dict[int, float] = {}
        for movie_id, count in count_by_movie.items():
            avg = sum_by_movie[movie_id] / count
            popularity[movie_id] = avg * math.log1p(count)

        self._popularity = popularity
        return popularity

    @staticmethod
    def _parse_title_year(title_raw: str) -> tuple[str, int | None]:
        match = TITLE_YEAR_RE.match(title_raw)
        if not match:
            return title_raw, None
        return match.group("title"), int(match.group("year"))

