from __future__ import annotations

import json
import re
import sys
from pathlib import Path

# 允许直接 python scripts/import_movielens_to_mysql.py 执行
BACKEND_ROOT = Path(__file__).resolve().parents[1]
if str(BACKEND_ROOT) not in sys.path:
    sys.path.insert(0, str(BACKEND_ROOT))

from sqlalchemy import delete, select  # noqa: E402

from app.core.config import get_settings  # noqa: E402
from app.db.models import (  # noqa: E402
    MediaItemRow,
    ModelArtifactRow,
    PassengerHistoryRow,
    PassengerRow,
    TrainingMetricRowDB,
    UserRatingRow,
)
from app.db.session import Base, get_engine, get_session_factory  # noqa: E402

TITLE_YEAR_RE = re.compile(r"^(?P<title>.*)\s+\((?P<year>\d{4})\)$")


def parse_title_year(title_raw: str) -> tuple[str, int | None]:
    match = TITLE_YEAR_RE.match(title_raw)
    if not match:
        return title_raw, None
    return match.group("title"), int(match.group("year"))


def load_item_mapping(backend_data_dir: Path) -> dict[int, int]:
    path = backend_data_dir / "item_mapping.json"
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}

    mapping: dict[int, int] = {}
    if isinstance(data, dict):
        # 兼容 {"1": 0} 或 {"raw_to_index": {"1": 0}}
        raw = data.get("raw_to_index") or data.get("movie_id_to_index") or data
        if isinstance(raw, dict):
            for k, v in raw.items():
                try:
                    mapping[int(k)] = int(v)
                except Exception:
                    pass
    return mapping


def import_movies(session, settings) -> int:
    movies_path = settings.movielens_data_dir / "movies.dat"
    media_json_path = settings.backend_data_dir / "media_items.json"
    item_mapping = load_item_mapping(settings.backend_data_dir)

    rows: list[MediaItemRow] = []
    if media_json_path.exists():
        data = json.loads(media_json_path.read_text(encoding="utf-8"))
        for item in data:
            movie_id = int(item["original_movie_id"])
            rows.append(
                MediaItemRow(
                    media_code=str(item.get("id") or f"movie-{movie_id}"),
                    title=item["title"],
                    release_year=item.get("year"),
                    genres_json=item.get("genres") or [],
                    original_movie_id=movie_id,
                    algorithm_item_id=item.get("algorithm_item_id") or item_mapping.get(movie_id),
                )
            )
    elif movies_path.exists():
        with movies_path.open("r", encoding="latin-1") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                movie_id_raw, title_raw, genres_raw = line.split("::", 2)
                movie_id = int(movie_id_raw)
                title, year = parse_title_year(title_raw)
                rows.append(
                    MediaItemRow(
                        media_code=f"movie-{movie_id}",
                        title=title,
                        release_year=year,
                        genres_json=[g for g in genres_raw.split("|") if g],
                        original_movie_id=movie_id,
                        algorithm_item_id=item_mapping.get(movie_id),
                    )
                )


    session.execute(delete(MediaItemRow))
    if rows:
        session.add_all(rows)
    return len(rows)


def import_ratings(session, settings, batch_size: int = 5000) -> int:
    ratings_path = settings.movielens_data_dir / "ratings.dat"
    session.execute(delete(UserRatingRow))
    if not ratings_path.exists():
        return 0

    count = 0
    batch: list[UserRatingRow] = []
    with ratings_path.open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) < 4:
                continue
            user_id = int(parts[0])
            movie_id = int(parts[1])
            rating = float(parts[2])
            ts = int(parts[3])
            batch.append(
                UserRatingRow(
                    algorithm_user_id=user_id,
                    original_movie_id=movie_id,
                    rating=rating,
                    rating_timestamp=ts,
                    is_positive=rating >= 4.0,
                )
            )
            if len(batch) >= batch_size:
                session.add_all(batch)
                session.flush()
                count += len(batch)
                batch.clear()
    if batch:
        session.add_all(batch)
        session.flush()
        count += len(batch)
    return count


def import_passengers(session, settings) -> int:
    passengers_path = settings.backend_data_dir / "passengers.json"
    session.execute(delete(PassengerHistoryRow))
    session.execute(delete(PassengerRow))
    if not passengers_path.exists():
        return 0

    data = json.loads(passengers_path.read_text(encoding="utf-8"))
    count = 0
    for item in data:
        profile = item.get("profile_features") or {}
        row = PassengerRow(
            passenger_code=str(item["id"]),
            name=str(item.get("name") or item["id"]),
            seat=str(item.get("seat") or ""),
            algorithm_user_id=item.get("algorithm_user_id"),
            gender=profile.get("gender"),
            age=profile.get("age"),
            occupation=profile.get("occupation"),
            genre_preferences_json=profile.get("genre_preferences") or [],
            persona_label=item.get("persona_label"),
        )
        session.add(row)
        session.flush()
        for movie_id in item.get("history_item_ids") or []:
            session.add(
                PassengerHistoryRow(
                    passenger_id=row.id,
                    original_movie_id=int(movie_id),
                    source="passengers_json",
                )
            )
        count += 1
    return count


def import_metrics(session, settings) -> int:
    metrics_path = settings.lightgcn_metrics_path
    session.execute(delete(TrainingMetricRowDB))
    if not metrics_path.exists():
        return 0
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    rows = data.get("rows") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return 0
    for item in rows:
        session.add(
            TrainingMetricRowDB(
                model_name="lightgcn",
                model_version="v1",
                label=str(item.get("label", "")),
                mode=str(item.get("mode", "")),
                target=str(item.get("target", "")),
                metrics_json=item.get("metrics") or {},
            )
        )
    return len(rows)


def upsert_model_artifact(session, settings) -> None:
    session.execute(delete(ModelArtifactRow))
    session.add(
        ModelArtifactRow(
            model_name="lightgcn",
            model_version="v1",
            artifact_path=str(settings.lightgcn_model_path),
            metrics_path=str(settings.lightgcn_metrics_path),
            is_active=True,
        )
    )


def main() -> None:
    settings = get_settings()
    print(f"DATABASE_URL = {settings.database_url}")
    print(f"MovieLens dir = {settings.movielens_data_dir}")
    print(f"Backend data dir = {settings.backend_data_dir}")

    engine = get_engine()
    Base.metadata.create_all(bind=engine)
    session_factory = get_session_factory()

    with session_factory() as session:
        movie_count = import_movies(session, settings)
        print(f"imported media_items: {movie_count}")
        rating_count = import_ratings(session, settings)
        print(f"imported user_ratings: {rating_count}")
        passenger_count = import_passengers(session, settings)
        print(f"imported passengers: {passenger_count}")
        metric_count = import_metrics(session, settings)
        print(f"imported training_metrics: {metric_count}")
        upsert_model_artifact(session, settings)
        session.commit()

    print("MySQL import finished.")


if __name__ == "__main__":
    main()
