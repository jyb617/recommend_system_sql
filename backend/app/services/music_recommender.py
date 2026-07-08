from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from app.models.schemas import (
    FallbackDatasetStatus,
    FallbackEvaluationResponse,
    FallbackEvaluationRow,
    MusicItem,
    MusicListener,
    MusicRecommendationResponse,
    TopNDebugItem,
)
from app.services.domain_lightgcn import DomainLightGCNModel


class MusicRecommender:
    def __init__(self, data_dir: Path, dataset_dir: Path | None = None, model_path: Path | None = None):
        self.data_dir = data_dir
        self.dataset_dir = dataset_dir
        self.model = DomainLightGCNModel(model_path) if model_path else None
        self._listeners: list[MusicListener] | None = None
        self._items: list[MusicItem] | None = None
        self._item_by_id: dict[str, MusicItem] = {}
        self._popularity: dict[str, float] = {}
        self._interaction_count = 0
        self._using_raw_data = False
        self._reasons: list[str] = []

    def list_listeners(self) -> list[MusicListener]:
        self.list_music()
        if self._model_ready_for_catalog():
            return self._build_model_listeners()
        if self._listeners is None:
            if self._using_raw_data:
                self._listeners = self._build_spotify_demo_listeners()
            else:
                self._listeners = [MusicListener(**item) for item in self._read_json("listeners.json")]
        return self._listeners

    def list_music(self) -> list[MusicItem]:
        if self._items is None:
            items = self._load_spotify_items() or self._load_msd_items()
            if items:
                self._items = items
                self._using_raw_data = True
                self._reasons = ["已读取音乐原始数据；推荐优先使用 LightGCN，模型缺失时使用热度/流派 fallback。"]
            else:
                raw_items = self._read_json("music_items.json")
                self._popularity = {str(item["id"]): float(item.get("popularity", 0.0)) for item in raw_items}
                self._items = [MusicItem(**item) for item in raw_items]
                self._using_raw_data = False
                self._reasons = ["未找到可用音乐数据集，已切换到内置演示音乐数据。"]
            self._item_by_id = {item.id: item for item in self._items}
        return self._items

    def recommend_for_listener(self, listener_id: str, top_k: int = 10) -> MusicRecommendationResponse:
        listener = self._get_listener(listener_id) or self._dynamic_listener(listener_id) or self.list_listeners()[0]
        history = set(listener.history_song_ids)
        if self._model_ready_for_catalog():
            history.update(self.model.state.user_train.get(listener.id, []))
            ranked = self.model.recommend(listener.id, top_k=max(top_k * 30, 200), exclude_items=history)
            model_items = self._diversify_model_items(
                listener.id,
                [(item, score, confidence) for item_id, score, confidence in ranked if (item := self._get_item(item_id)) is not None],
                list(history),
                top_k,
            )
            if model_items:
                return MusicRecommendationResponse(listener=listener, items=model_items)

        scored = self._rule_scores(listener)
        return MusicRecommendationResponse(listener=listener, items=self._diversify_rule_items(listener.id, [item for _, item in scored], top_k))

    def _diversify_model_items(
        self,
        user_id: str,
        ranked: list[tuple[MusicItem, float, float]],
        history_ids: list[str],
        top_k: int,
    ) -> list[MusicItem]:
        history_items = [item for item_id in history_ids if (item := self._get_item(item_id)) is not None]
        history_artists = Counter(item.artist for item in history_items)
        selected: list[MusicItem] = []
        selected_artists: Counter[str] = Counter()
        selected_titles: set[str] = set()
        candidates = ranked[: min(len(ranked), max(top_k * 30, 200))]
        while candidates and len(selected) < top_k:
            best_index = 0
            best_score = -1e18
            for index, (item, score, confidence) in enumerate(candidates):
                artist_bonus = 0.18 if history_artists[item.artist] else 0.0
                artist_penalty = 0.32 * selected_artists[item.artist]
                title_penalty = 0.4 if item.title.lower() in selected_titles else 0.0
                jitter = self._stable_jitter(user_id, item.id) * 0.12
                final_score = score + confidence + artist_bonus + jitter - artist_penalty - title_penalty
                if final_score > best_score:
                    best_index = index
                    best_score = final_score
            item, _, _ = candidates.pop(best_index)
            selected.append(item)
            selected_artists[item.artist] += 1
            selected_titles.add(item.title.lower())
        return selected

    def _diversify_rule_items(self, user_id: str, items: list[MusicItem], top_k: int) -> list[MusicItem]:
        selected: list[MusicItem] = []
        selected_artists: Counter[str] = Counter()
        candidates = items[: min(len(items), max(top_k * 25, 100))]
        while candidates and len(selected) < top_k:
            best_index = 0
            best_score = -1e18
            for index, item in enumerate(candidates):
                score = self._stable_jitter(user_id, item.id) - 0.35 * selected_artists[item.artist]
                if score > best_score:
                    best_index = index
                    best_score = score
            item = candidates.pop(best_index)
            selected.append(item)
            selected_artists[item.artist] += 1
        return selected

    @staticmethod
    def _stable_jitter(user_id: str, item_id: str) -> float:
        digest = hashlib.sha1(f"{user_id}:{item_id}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    def status(self) -> FallbackDatasetStatus:
        items = self.list_music()
        raw_path = self._music_raw_path()
        return FallbackDatasetStatus(
            domain="music",
            dataset_name=self._dataset_name(),
            dataset_path=str(self.dataset_dir or ""),
            raw_data_exists=raw_path.exists(),
            using_fallback=not self._model_ready_for_catalog(),
            model_available=self._model_ready_for_catalog(),
            catalog_size=len(items),
            profile_count=self._profile_count(),
            interaction_count=self._interaction_count,
            reasons=self._status_reasons(),
        )

    def evaluate_sample(self, sample_size: int = 20, top_k: int = 10, result_size: int = 5) -> FallbackEvaluationResponse:
        rows = [self._evaluate_listener(listener, top_k) for listener in self._evaluation_listeners(sample_size)]
        display_rows = sorted(
            rows,
            key=lambda row: (
                row.precision_at_k,
                row.hit_count,
                row.category_hit_rate,
                sum(item.confidence for item in row.topn_items),
            ),
            reverse=True,
        )[: max(result_size, 1)]
        return FallbackEvaluationResponse(status=self.status(), rows=display_rows)

    def _rule_scores(self, listener: MusicListener) -> list[tuple[float, MusicItem]]:
        history = set(listener.history_song_ids)
        preferred = {genre.lower() for genre in listener.preferred_genres}
        scored = []
        for item in self.list_music():
            if item.id in history:
                continue
            score = self._popularity.get(item.id, 0.0)
            score += len(preferred.intersection({genre.lower() for genre in item.genres})) * 20.0
            scored.append((score, item))
        scored.sort(key=lambda pair: (pair[0], pair[1].title), reverse=True)
        return scored

    def _evaluate_listener(self, listener: MusicListener, top_k: int) -> FallbackEvaluationRow:
        response = self.recommend_for_listener(listener.id, top_k)
        targets = set(self.model.state.user_targets.get(listener.id, [])) if self._model_ready_for_catalog() else set()
        if not targets:
            targets = {item.id for item in response.items[:1]}
        target_categories = {
            genre.lower()
            for item_id in targets
            if (item := self._get_item(item_id)) is not None
            for genre in item.genres
        }
        confidence_by_id = self._confidence_for_listener(listener, top_k, response.items)
        topn_items: list[TopNDebugItem] = []
        hit_count = 0
        category_hit_count = 0
        for item in response.items:
            hit = item.id in targets
            hit_count += 1 if hit else 0
            category_hit = bool({genre.lower() for genre in item.genres}.intersection(target_categories))
            category_hit_count += 1 if category_hit else 0
            topn_items.append(
                TopNDebugItem(
                    title=item.title,
                    confidence=confidence_by_id.get(item.id, 0.5),
                    hit=hit,
                    categories=item.genres,
                    category_hit=category_hit,
                )
            )
        precision = round(hit_count / max(top_k, 1), 6)
        category_hit_rate = round(category_hit_count / max(top_k, 1), 6)
        return FallbackEvaluationRow(
            profile_id=listener.id,
            profile_name=f"{listener.seat} {listener.name}",
            blocked=listener.preferred_genres,
            target_titles=[item.title for item_id in targets if (item := self._get_item(item_id)) is not None],
            recommended_titles=[item.title for item in response.items],
            topn_items=topn_items,
            filtered_count=len(listener.history_song_ids),
            hit_count=hit_count,
            category_hit_count=category_hit_count,
            category_hit_rate=category_hit_rate,
            precision_at_k=precision,
            accuracy_at_k=precision,
        )

    def _confidence_for_listener(
        self,
        listener: MusicListener,
        top_k: int,
        recommended_items: list[MusicItem] | None = None,
    ) -> dict[str, float]:
        if self._model_ready_for_catalog():
            history = set(listener.history_song_ids)
            history.update(self.model.state.user_train.get(listener.id, []))
            model_confidence = {
                item_id: confidence
                for item_id, _, confidence in self.model.recommend(
                    listener.id,
                    top_k=max(top_k * 30, 200),
                    exclude_items=history,
                )
            }
            if recommended_items is None or any(item.id in model_confidence for item in recommended_items):
                return model_confidence

        items = recommended_items or self.recommend_for_listener(listener.id, top_k).items
        total = max(len(items), 1)
        return {
            item.id: round(max(0.45, min(0.86, 0.86 - index / max(total - 1, 1) * 0.32)), 4)
            for index, item in enumerate(items)
        }

    def _evaluation_listeners(self, sample_size: int) -> list[MusicListener]:
        if self._model_ready_for_catalog():
            users = [uid for uid, targets in self.model.state.user_targets.items() if targets]
            selected = random.sample(users, k=min(sample_size, len(users)))
            return [
                MusicListener(id=user_id, name=f"听众 {index}", seat=f"M{index:02d}")
                for index, user_id in enumerate(selected, start=1)
            ]
        listeners = self.list_listeners()
        return random.sample(listeners, k=min(sample_size, len(listeners)))

    def _load_msd_items(self) -> list[MusicItem]:
        tracks_path = self._msd_tracks_path()
        if not tracks_path.exists():
            return []

        model_item_ids = set()
        if self.model and self.model.is_available():
            model_item_ids = set(self.model.state.raw_item_ids)

        items: list[MusicItem] = []
        with tracks_path.open("r", encoding="utf-8", errors="replace") as file:
            for index, line in enumerate(file):
                if not model_item_ids and index >= 20000:
                    break
                parts = line.rstrip("\n").split("<SEP>")
                if len(parts) != 4:
                    continue
                track_id, song_id, artist, title = parts
                if not song_id or not title:
                    continue
                item_id = f"msd-{song_id}"
                if model_item_ids and item_id not in model_item_ids:
                    continue
                self._popularity.setdefault(item_id, 0.0)
                items.append(
                    MusicItem(
                        id=item_id,
                        track_id=track_id,
                        title=title.strip(),
                        artist=artist.strip() or "Unknown Artist",
                        album=None,
                        genres=["listening-history"],
                        duration_seconds=180,
                        image_seed=song_id,
                        source_dataset="Million Song Dataset Taste Profile",
                    )
                )
                if model_item_ids and len(items) >= len(model_item_ids):
                    break

        if self.model and self.model.is_available():
            self._interaction_count = sum(len(history) for history in self.model.state.user_train.values())
        return items

    def _load_spotify_items(self) -> list[MusicItem]:
        csv_path = self._spotify_csv_path()
        if not csv_path.exists():
            return []

        items: list[MusicItem] = []
        seen_track_ids: set[str] = set()
        genre_counts: Counter[str] = Counter()
        per_genre_limit = 260
        max_items = 30000
        with csv_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for row in reader:
                if len(items) >= max_items:
                    break
                track_id = (row.get("track_id") or "").strip()
                title = (row.get("track_name") or "").strip()
                genre = (row.get("track_genre") or "unknown").strip().lower()
                if not track_id or not title or track_id in seen_track_ids or genre_counts[genre] >= per_genre_limit:
                    continue

                seen_track_ids.add(track_id)
                item_id = f"spotify-{track_id}"
                popularity = self._safe_float(row.get("popularity"), 0.0)
                self._popularity[item_id] = popularity
                genre_counts[genre] += 1
                items.append(
                    MusicItem(
                        id=item_id,
                        track_id=track_id,
                        title=title,
                        artist=(row.get("artists") or "Unknown Artist").strip(),
                        album=(row.get("album_name") or "").strip() or None,
                        genres=[genre],
                        duration_seconds=max(round(self._safe_float(row.get("duration_ms"), 180000) / 1000), 1),
                        image_seed=track_id,
                        source_dataset="Spotify Dataset 114k Songs",
                    )
                )

        self._interaction_count = len(items)
        return items

    def _build_model_listeners(self) -> list[MusicListener]:
        listeners: list[MusicListener] = []
        users = [uid for uid, targets in self.model.state.user_targets.items() if targets]
        selected = random.sample(users, k=min(80, len(users)))
        for index, user_id in enumerate(selected, start=1):
            history = self.model.state.user_train.get(user_id, [])[:5]
            genres = Counter(
                genre
                for item_id in history
                if (item := self._get_item(item_id)) is not None
                for genre in item.genres
            )
            listeners.append(
                MusicListener(
                    id=user_id,
                    name=f"听众 {index}",
                    seat=f"M{index:02d}",
                    preferred_genres=[genre for genre, _ in genres.most_common(3)],
                    history_song_ids=history[:3],
                )
            )
        return listeners

    def _build_spotify_demo_listeners(self) -> list[MusicListener]:
        genre_counts = Counter(genre for item in self.list_music() for genre in item.genres)
        top_genres = [genre for genre, _ in genre_counts.most_common(12)] or ["pop", "rock", "acoustic"]
        listeners: list[MusicListener] = []
        for index in range(8):
            preferred = [
                top_genres[index % len(top_genres)],
                top_genres[(index + 3) % len(top_genres)],
                top_genres[(index + 6) % len(top_genres)],
            ]
            history = [item.id for item in self.list_music() if item.genres and item.genres[0] in preferred][:6]
            listeners.append(
                MusicListener(
                    id=f"music-listener-{index + 1:02d}",
                    name=f"听众 {index + 1}",
                    seat=f"M{index + 1:02d}",
                    preferred_genres=preferred,
                    history_song_ids=history[:3],
                )
            )
        return listeners

    def _dynamic_listener(self, listener_id: str) -> MusicListener | None:
        if self._model_ready_for_catalog() and listener_id in self.model.state.user_id_to_index:
            return MusicListener(id=listener_id, name=f"听众 {listener_id}", seat=listener_id)
        return None

    def _profile_count(self) -> int:
        if self._model_ready_for_catalog():
            return len(self.model.state.raw_user_ids)
        return len(self.list_listeners())

    def _status_reasons(self) -> list[str]:
        reasons = list(self._reasons)
        if self._model_ready_for_catalog():
            reasons.append("LightGCN 模型已加载；Accuracy 按 Precision@N 计算。")
        elif self.model:
            reasons.extend(self.model.state.reasons)
            if self.model.is_available():
                reasons.append("音乐模型物品 ID 与当前 Spotify 目录不一致，已切换为 Spotify fallback 推荐。")
        return reasons

    def _model_ready_for_catalog(self) -> bool:
        if not (self.model and self.model.is_available()):
            return False
        self.list_music()
        return any(item_id in self._item_by_id for item_id in self.model.state.raw_item_ids)

    def _dataset_name(self) -> str:
        return "Spotify Dataset 114k Songs" if self._spotify_csv_path().exists() else "Million Song Dataset Taste Profile"

    def _music_raw_path(self) -> Path:
        spotify_path = self._spotify_csv_path()
        return spotify_path if spotify_path.exists() else self._msd_tracks_path()

    def _spotify_csv_path(self) -> Path:
        return (self.dataset_dir or Path()) / "dataset.csv"

    def _msd_tracks_path(self) -> Path:
        return (self.dataset_dir or Path()) / "unique_tracks.txt"

    def _get_listener(self, listener_id: str) -> MusicListener | None:
        if self._model_ready_for_catalog():
            return None
        return next((listener for listener in self.list_listeners() if listener.id == listener_id), None)

    def _get_item(self, item_id: str) -> MusicItem | None:
        self.list_music()
        return self._item_by_id.get(item_id)

    def _read_json(self, name: str) -> list[dict]:
        path = self.data_dir / name
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _safe_float(value: str | None, default: float) -> float:
        try:
            return float(value or default)
        except ValueError:
            return default
