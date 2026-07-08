from __future__ import annotations

import json
import math
import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import torch

from app.core.config import Settings
from app.models.schemas import (
    DebugScore,
    DebugTrace,
    EvaluationBatchResponse,
    EvaluationBatchSummary,
    EvaluationMetrics,
    EvaluationResponse,
    FallbackComparison,
    GenreStats,
    InferenceRequest,
    ModelStatus,
    Passenger,
    ProfileFeatures,
    RecommendationItem,
    RecommendationResponse,
    TrainingMetricRow,
    TrainingMetricsResponse,
)
from app.services.fallback_recommender import FallbackRecommender
from app.services.movielens_catalog_service import MovieLensCatalogService
from app.services.passenger_service import PassengerService


@dataclass
class LightGCNState:
    ready: bool = False
    reasons: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    user_embedding: torch.Tensor | None = None
    item_embedding: torch.Tensor | None = None
    raw_user_ids: list[int] = field(default_factory=list)
    raw_movie_ids: list[int] = field(default_factory=list)
    user_id_to_index: dict[int, int] = field(default_factory=dict)
    movie_id_to_index: dict[int, int] = field(default_factory=dict)
    user_train: dict[int, list[int]] = field(default_factory=dict)
    user_targets: dict[int, list[int]] = field(default_factory=dict)
    metrics_rows: list[TrainingMetricRow] = field(default_factory=list)


class LightGCNRecommender:
    def __init__(
        self,
        settings: Settings,
        catalog: MovieLensCatalogService,
        passenger_service: PassengerService,
        fallback: FallbackRecommender,
    ):
        self.settings = settings
        self.catalog = catalog
        self.passenger_service = passenger_service
        self.fallback = fallback
        self.state = LightGCNState()
        self.reload_model()

    def reload_model(self) -> ModelStatus:
        self.state = LightGCNState()
        if not self.settings.lightgcn_model_path.exists():
            self.state.reasons = ["missing_lightgcn_model"]
            return self.status()

        try:
            try:
                payload = torch.load(
                    self.settings.lightgcn_model_path,
                    map_location="cpu",
                    weights_only=False,
                )
            except TypeError:
                payload = torch.load(self.settings.lightgcn_model_path, map_location="cpu")
            self._load_payload(payload)
            self._load_metrics_sidecar()
        except Exception as exc:  # noqa: BLE001 - surface artifact load failures in API status.
            self.state = LightGCNState(reasons=[f"lightgcn_load_failed:{exc}"])
        return self.status()

    def is_available(self) -> bool:
        return self.state.ready and self.state.user_embedding is not None and self.state.item_embedding is not None

    def status(self) -> ModelStatus:
        return ModelStatus(
            algorithm_name="lightgcn",
            raw_data_exists=self.catalog.raw_data_exists(),
            processed_data_exists=False,
            model_artifact_exists=self.settings.lightgcn_model_path.exists(),
            checkpoint_exists=False,
            model_loaded=self.is_available(),
            fallback_enabled=True,
            device="cpu_inference",
            processed_data_path="",
            model_artifact_path=str(self.settings.lightgcn_model_path),
            checkpoint_path=None,
            reasons=list(self.state.reasons),
            tie_break="none",
            eval_batch_size=0,
            usernum=len(self.state.raw_user_ids) if self.state.ready else None,
            itemnum=len(self.state.raw_movie_ids) if self.state.ready else None,
            feature_dim=(
                int(self.state.item_embedding.shape[1])
                if self.state.item_embedding is not None
                else None
            ),
            user_split_counts={
                "lightgcn_users": len(self.state.raw_user_ids),
                "lightgcn_eval_users": len(self.state.user_targets),
            },
            missing_keys_count=0,
            unexpected_keys_count=0,
        )

    def list_passengers(self, sample_size: int = 10) -> list[Passenger]:
        if not self.is_available():
            return self.passenger_service.list_passengers()

        users = [uid for uid, targets in self.state.user_targets.items() if targets]
        selected = random.sample(users, k=min(sample_size, len(users)))
        return [
            Passenger(
                id=f"ml-user-{uid}",
                name=str(uid),
                seat=f"ID {uid}",
                algorithm_user_id=uid,
                profile_features=ProfileFeatures(),
                history_item_ids=self.state.user_train.get(uid, [])[-5:],
                persona_label="MovieLens LightGCN 用户",
            )
            for uid in selected
        ]

    def recommend_for_passenger(self, passenger_id: str, top_k: int | None = None) -> RecommendationResponse:
        passenger = self.passenger_service.get_passenger(passenger_id)
        if passenger is None:
            passenger = self._passenger_from_dynamic_id(passenger_id)
        if passenger is None:
            return self.fallback.recommend(
                top_k=top_k or self.settings.default_top_k,
                model_status=self.status(),
                reasons=["passenger_not_found"],
            )
        return self.infer(
            InferenceRequest(
                algorithm_user_id=passenger.algorithm_user_id,
                profile_features=passenger.profile_features,
                history_item_ids=[] if passenger.id.startswith("ml-user-") else passenger.history_item_ids,
                top_k=top_k or self.settings.default_top_k,
            )
        )

    def infer(self, request: InferenceRequest) -> RecommendationResponse:
        top_k = request.top_k or self.settings.default_top_k
        if not self.is_available():
            return self.fallback.recommend(
                top_k=top_k,
                model_status=self.status(),
                reasons=self.status().reasons or ["lightgcn_unavailable"],
                profile_features=request.profile_features,
                exclude_movie_ids=set(request.history_item_ids),
                input_algorithm_user_id=request.algorithm_user_id,
            )

        user_vec, history, resolution = self._resolve_user_vector(request)
        if user_vec is None:
            return self.fallback.recommend(
                top_k=top_k,
                model_status=self.status(),
                reasons=["lightgcn_user_or_history_missing"],
                profile_features=request.profile_features,
                exclude_movie_ids=set(request.history_item_ids),
                input_algorithm_user_id=request.algorithm_user_id,
            )

        scored = self._rank_with_vector(user_vec, exclude_movie_ids=set(history), top_k=top_k)
        items = self._items_from_scores(scored, top_k)
        if not items:
            return self.fallback.recommend(
                top_k=top_k,
                model_status=self.status(),
                reasons=["lightgcn_no_candidates"],
                profile_features=request.profile_features,
                exclude_movie_ids=set(history),
                input_algorithm_user_id=request.algorithm_user_id,
            )

        trace = DebugTrace(
            source="lightgcn_model",
            start_type="lightgcn",
            reasons=[],
            input_algorithm_user_id=request.algorithm_user_id,
            resolved_user_id=request.algorithm_user_id,
            id_resolution=resolution,
            used_history_item_ids=history[-20:],
            filtered_seen_movie_ids=sorted(set(history)),
            score_range=self._score_range([score for _, score in scored[:top_k]]),
            raw_scores=[
                DebugScore(
                    original_movie_id=item.original_movie_id,
                    title=item.title,
                    score=item.score,
                    confidence=item.confidence,
                    mapped=True,
                )
                for item in items
            ],
            extra={
                "algorithm": "LightGCN",
                "embedding_dim": self.status().feature_dim,
            },
        )
        return RecommendationResponse(
            items=items,
            source="lightgcn_model",
            start_type="lightgcn",
            model_status=self.status(),
            debug_trace=trace,
        )

    def training_metrics(self) -> TrainingMetricsResponse:
        status = self.status()
        if not self.is_available():
            return TrainingMetricsResponse(
                available=False,
                reasons=status.reasons or ["lightgcn_unavailable"],
                model_status=status,
                tie_break="none",
                eval_batch_size=0,
            )
        return TrainingMetricsResponse(
            available=True,
            reasons=[],
            model_status=status,
            tie_break="none",
            eval_batch_size=0,
            rows=self.state.metrics_rows,
        )

    def evaluate_for_passenger(self, passenger_id: str, top_k: int | None = None) -> EvaluationResponse:
        k = top_k or self.settings.default_top_k
        passenger = self.passenger_service.get_passenger(passenger_id) or self._passenger_from_dynamic_id(passenger_id)
        if passenger is None:
            return self._unavailable_evaluation(passenger_id, None, k, ["passenger_not_found"])
        if not self.is_available():
            return self._unavailable_evaluation(passenger_id, passenger.algorithm_user_id, k, self.status().reasons)

        user_id = passenger.algorithm_user_id
        if user_id is None or user_id not in self.state.user_targets:
            return self._unavailable_evaluation(passenger_id, user_id, k, ["holdout_targets_missing"])

        user_index = self.state.user_id_to_index.get(user_id)
        if user_index is None or self.state.user_embedding is None:
            return self._unavailable_evaluation(passenger_id, user_id, k, ["user_embedding_missing"])

        history = self.state.user_train.get(user_id, [])
        targets = self.state.user_targets[user_id]
        user_vec = self.state.user_embedding[user_index]
        full_ranked = self._rank_with_vector(
            user_vec,
            exclude_movie_ids=set(history),
            top_k=len(self.state.raw_movie_ids),
        )
        target_ranks = self._target_ranks(full_ranked, targets)
        metrics = self._metrics_from_ranks(target_ranks, k, len(targets))
        response = self.infer(InferenceRequest(algorithm_user_id=user_id, top_k=k))

        fallback_response = self.fallback.recommend(
            top_k=k,
            model_status=self.status(),
            reasons=["evaluation_baseline"],
            exclude_movie_ids=set(history),
            input_algorithm_user_id=user_id,
        )
        fallback_ranks = self._fallback_target_ranks(targets, set(history))
        fallback_metrics = self._metrics_from_ranks(fallback_ranks, k, len(targets))
        comparison = FallbackComparison(
            fallback_rank=min(fallback_ranks) if fallback_ranks else None,
            fallback_target_ranks=fallback_ranks,
            fallback_hit=fallback_metrics.target_hit,
            fallback_hit_count=fallback_metrics.hit_count,
            fallback_precision_at_k=fallback_metrics.precision_at_k,
            fallback_recall_at_k=fallback_metrics.recall_at_k,
            rank_delta=self._rank_delta(target_ranks, fallback_ranks),
            ndcg_delta=round(metrics.ndcg_at_k - fallback_metrics.ndcg_at_k, 6),
            model_better_than_fallback=self._is_model_better(metrics, fallback_metrics, target_ranks, fallback_ranks),
        )

        target_items = self._target_items(targets, metrics)
        history_genres = self._genre_stats(history)
        recommendation_genres = self._genre_stats([item.original_movie_id for item in response.items])
        genre_overlap = self._genre_overlap(history_genres, recommendation_genres)
        category_hit_count, category_hit_rate = self._category_hits(response.items, targets, k)
        metrics.category_hit_count = category_hit_count
        metrics.category_hit_rate = category_hit_rate

        return EvaluationResponse(
            passenger_id=passenger_id,
            algorithm_user_id=user_id,
            resolved_user_id=user_id,
            available=True,
            reasons=[],
            top_k=k,
            source="lightgcn_model",
            start_type="lightgcn",
            target_item=target_items[0] if target_items else None,
            target_items=target_items,
            metrics=metrics,
            fallback_comparison=comparison,
            genre_overlap_score=genre_overlap,
            history_genres=history_genres,
            recommendation_genres=recommendation_genres,
            model_recommendations=response.items,
            fallback_recommendations=fallback_response.items,
            diagnosis=self._diagnose(metrics, comparison, genre_overlap),
        )

    def evaluate_passenger_sample(
        self,
        sample_size: int = 30,
        top_k: int | None = None,
        result_size: int = 5,
    ) -> EvaluationBatchResponse:
        k = top_k or self.settings.default_top_k
        passengers = self.list_passengers(sample_size=sample_size)
        rows = [self.evaluate_for_passenger(passenger.id, top_k=k) for passenger in passengers]
        available = [row for row in rows if row.available]
        denom = max(len(available), 1)
        summary = EvaluationBatchSummary(
            evaluated_users=len(rows),
            available_users=len(available),
            avg_accuracy_at_k=round(sum(row.metrics.accuracy_at_k for row in available) / denom, 6),
            avg_precision_at_k=round(sum(row.metrics.precision_at_k for row in available) / denom, 6),
            avg_recall_at_k=round(sum(row.metrics.recall_at_k for row in available) / denom, 6),
            avg_ndcg_at_k=round(sum(row.metrics.ndcg_at_k for row in available) / denom, 6),
            avg_hr_at_k=round(sum(row.metrics.hr_at_k for row in available) / denom, 6),
            avg_genre_overlap_score=round(sum(row.genre_overlap_score for row in available) / denom, 6),
            avg_category_hit_rate=round(sum(row.metrics.category_hit_rate for row in available) / denom, 6),
            model_better_count=sum(1 for row in available if row.fallback_comparison.model_better_than_fallback),
        )
        display_rows = sorted(
            rows,
            key=lambda row: (
                row.available,
                row.metrics.precision_at_k,
                row.metrics.hit_count,
                row.metrics.category_hit_rate,
                row.metrics.ndcg_at_k,
                row.genre_overlap_score,
            ),
            reverse=True,
        )[: max(result_size, 1)]
        return EvaluationBatchResponse(
            top_k=k,
            model_status=self.status(),
            summary=summary,
            rows=display_rows,
        )

    def _load_payload(self, payload: dict[str, Any]) -> None:
        raw_user_ids = [int(uid) for uid in payload["raw_user_ids"]]
        raw_movie_ids = [int(mid) for mid in payload["raw_movie_ids"]]
        user_embedding = payload["user_embedding"].detach().cpu().float()
        item_embedding = payload["item_embedding"].detach().cpu().float()
        user_train = {
            int(uid): [int(mid) for mid in movies]
            for uid, movies in payload.get("user_train", {}).items()
        }
        user_targets = {
            int(uid): [int(mid) for mid in movies]
            for uid, movies in payload.get("user_targets", {}).items()
        }
        metrics_rows = [
            TrainingMetricRow(**row)
            for row in payload.get("metrics_rows", [])
        ]
        self.state = LightGCNState(
            ready=True,
            metadata=dict(payload.get("metadata", {})),
            user_embedding=user_embedding,
            item_embedding=item_embedding,
            raw_user_ids=raw_user_ids,
            raw_movie_ids=raw_movie_ids,
            user_id_to_index={uid: idx for idx, uid in enumerate(raw_user_ids)},
            movie_id_to_index={mid: idx for idx, mid in enumerate(raw_movie_ids)},
            user_train=user_train,
            user_targets=user_targets,
            metrics_rows=metrics_rows,
        )

    def _load_metrics_sidecar(self) -> None:
        if self.state.metrics_rows or not self.settings.lightgcn_metrics_path.exists():
            return
        try:
            data = json.loads(self.settings.lightgcn_metrics_path.read_text(encoding="utf-8"))
            self.state.metrics_rows = [TrainingMetricRow(**row) for row in data.get("rows", [])]
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            return

    def _resolve_user_vector(self, request: InferenceRequest) -> tuple[torch.Tensor | None, list[int], str]:
        if self.state.user_embedding is None or self.state.item_embedding is None:
            return None, [], "missing_embeddings"

        if request.algorithm_user_id is not None:
            user_id = int(request.algorithm_user_id)
            user_index = self.state.user_id_to_index.get(user_id)
            if user_index is not None:
                return (
                    self.state.user_embedding[user_index],
                    list(self.state.user_train.get(user_id, [])),
                    "raw_movielens_user_id",
                )

        history = list(request.history_item_ids or [])
        item_indices = [self.state.movie_id_to_index[mid] for mid in history if mid in self.state.movie_id_to_index]
        if item_indices:
            return self.state.item_embedding[item_indices].mean(dim=0), history, "history_item_mean"
        return None, history, "unresolved"

    def _rank_with_vector(
        self,
        user_vec: torch.Tensor,
        exclude_movie_ids: set[int],
        top_k: int,
    ) -> list[tuple[int, float]]:
        assert self.state.item_embedding is not None
        scores = torch.mv(self.state.item_embedding, user_vec.float())
        for movie_id in exclude_movie_ids:
            item_index = self.state.movie_id_to_index.get(movie_id)
            if item_index is not None:
                scores[item_index] = -torch.inf
        k = min(max(top_k, 1), scores.numel())
        values, indices = torch.topk(scores, k=k)
        return [
            (self.state.raw_movie_ids[int(idx)], float(score))
            for score, idx in zip(values.tolist(), indices.tolist(), strict=True)
            if math.isfinite(float(score))
        ]

    def _items_from_scores(self, scored: list[tuple[int, float]], top_k: int) -> list[RecommendationItem]:
        if not scored:
            return []
        top_scores = [score for _, score in scored[:top_k]]
        min_score = min(top_scores)
        max_score = max(top_scores)
        span = max_score - min_score
        items: list[RecommendationItem] = []
        for movie_id, score in scored[:top_k]:
            media = self.catalog.get_by_movie_id(movie_id)
            if media is None:
                continue
            normalized = 0.5 if span == 0 else (score - min_score) / span
            confidence = round(max(0.45, min(0.96, 0.5 + normalized * 0.46)), 4)
            items.append(
                RecommendationItem(
                    id=media.id,
                    title=media.title,
                    year=media.year,
                    genres=media.genres,
                    original_movie_id=media.original_movie_id,
                    algorithm_item_id=self.state.movie_id_to_index.get(media.original_movie_id),
                    score=round(float(score), 6),
                    confidence=confidence,
                    source="lightgcn_model",
                    reason="LightGCN 用户-电影图嵌入推荐",
                )
            )
        return items

    @staticmethod
    def _target_ranks(ranked: list[tuple[int, float]], targets: list[int]) -> list[int]:
        rank_by_movie = {movie_id: idx for idx, (movie_id, _) in enumerate(ranked, start=1)}
        return sorted(rank_by_movie[target] for target in targets if target in rank_by_movie)

    def _fallback_target_ranks(self, targets: list[int], exclude_movie_ids: set[int]) -> list[int]:
        ranked = self.catalog.recommend_popular(
            top_k=len(self.catalog.list_media()),
            exclude_movie_ids=exclude_movie_ids,
        )
        rank_by_movie = {media.original_movie_id: idx for idx, (media, _) in enumerate(ranked, start=1)}
        return sorted(rank_by_movie[target] for target in targets if target in rank_by_movie)

    @staticmethod
    def _metrics_from_ranks(ranks: list[int], top_k: int, target_count: int) -> EvaluationMetrics:
        hits = [rank for rank in ranks if rank <= top_k]
        hit_count = len(hits)
        ideal_count = min(target_count, top_k)
        ideal_dcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_count))
        dcg = sum(1.0 / math.log2(rank + 1) for rank in hits)
        hit = hit_count > 0
        return EvaluationMetrics(
            accuracy_at_k=1.0 if hit else 0.0,
            hit_at_k=1.0 if hit else 0.0,
            precision_at_k=round(hit_count / max(top_k, 1), 6),
            recall_at_k=round(hit_count / max(target_count, 1), 6),
            ndcg_at_k=round(dcg / ideal_dcg, 6) if ideal_dcg else 0.0,
            hr_at_k=1.0 if hit else 0.0,
            target_rank=min(ranks) if ranks else None,
            target_ranks=ranks,
            target_count=target_count,
            hit_count=hit_count,
            target_hit=hit,
        )

    def _target_items(self, targets: list[int], metrics: EvaluationMetrics) -> list[RecommendationItem]:
        hit_ranks = set(metrics.target_ranks)
        items: list[RecommendationItem] = []
        for movie_id in targets:
            media = self.catalog.get_by_movie_id(movie_id)
            if media is None:
                continue
            items.append(
                RecommendationItem(
                    id=media.id,
                    title=media.title,
                    year=media.year,
                    genres=media.genres,
                    original_movie_id=media.original_movie_id,
                    algorithm_item_id=self.state.movie_id_to_index.get(media.original_movie_id),
                    score=None,
                    confidence=1.0 if hit_ranks else 0.0,
                    source="lightgcn_model",
                    reason="测试集中保留的最后几部真实喜欢电影",
                )
            )
        return items

    @staticmethod
    def _rank_delta(model_ranks: list[int], fallback_ranks: list[int]) -> int | None:
        if not model_ranks or not fallback_ranks:
            return None
        return min(fallback_ranks) - min(model_ranks)

    @staticmethod
    def _is_model_better(
        metrics: EvaluationMetrics,
        fallback_metrics: EvaluationMetrics,
        model_ranks: list[int],
        fallback_ranks: list[int],
    ) -> bool:
        if metrics.hit_count != fallback_metrics.hit_count:
            return metrics.hit_count > fallback_metrics.hit_count
        if model_ranks and fallback_ranks:
            return min(model_ranks) < min(fallback_ranks)
        return False

    def _genre_stats(self, movie_ids: list[int]) -> GenreStats:
        counter: Counter[str] = Counter()
        for movie_id in movie_ids:
            media = self.catalog.get_by_movie_id(movie_id)
            if media:
                counter.update(media.genres)
        return GenreStats(genres=dict(counter), top_genres=[genre for genre, _ in counter.most_common(5)])

    @staticmethod
    def _genre_overlap(history: GenreStats, recommendations: GenreStats) -> float:
        a = set(history.genres)
        b = set(recommendations.genres)
        if not a or not b:
            return 0.0
        return round(len(a & b) / len(a | b), 6)

    def _category_hits(
        self,
        recommendations: list[RecommendationItem],
        targets: list[int],
        top_k: int,
    ) -> tuple[int, float]:
        target_genres = {
            genre.lower()
            for movie_id in targets
            if (media := self.catalog.get_by_movie_id(movie_id)) is not None
            for genre in media.genres
        }
        if not target_genres:
            return 0, 0.0
        hit_count = sum(
            1
            for item in recommendations[:top_k]
            if {genre.lower() for genre in item.genres}.intersection(target_genres)
        )
        return hit_count, round(hit_count / max(top_k, 1), 6)

    @staticmethod
    def _score_range(scores: list[float]) -> dict[str, float] | None:
        if not scores:
            return None
        return {"min": round(min(scores), 6), "max": round(max(scores), 6)}

    @staticmethod
    def _diagnose(metrics: EvaluationMetrics, comparison: FallbackComparison, genre_overlap: float) -> str:
        if metrics.hit_count > 0 and comparison.model_better_than_fallback:
            return "LightGCN 命中保留电影，且整体排名优于热门 fallback。"
        if metrics.hit_count > 0:
            return "LightGCN 命中保留电影，推荐结果有效。"
        if comparison.model_better_than_fallback:
            return "未命中 Top-K，但保留电影排名优于热门 fallback。"
        if genre_overlap >= 0.3:
            return "未命中保留电影，但推荐类型与历史偏好较接近。"
        return "该用户暂未体现明显 LightGCN 效果。"

    def _unavailable_evaluation(
        self,
        passenger_id: str,
        algorithm_user_id: int | None,
        top_k: int,
        reasons: list[str],
    ) -> EvaluationResponse:
        return EvaluationResponse(
            passenger_id=passenger_id,
            algorithm_user_id=algorithm_user_id,
            available=False,
            reasons=reasons,
            top_k=top_k,
            source="fallback",
            start_type="fallback",
            diagnosis="无法计算 LightGCN 多目标指标：" + "；".join(reasons),
        )

    @staticmethod
    def _dynamic_user_id(passenger_id: str) -> int | None:
        prefix = "ml-user-"
        if not passenger_id.startswith(prefix):
            return None
        raw = passenger_id[len(prefix) :]
        return int(raw) if raw.isdigit() else None

    def _passenger_from_dynamic_id(self, passenger_id: str) -> Passenger | None:
        user_id = self._dynamic_user_id(passenger_id)
        if user_id is None or user_id not in self.state.user_id_to_index:
            return None
        return Passenger(
            id=passenger_id,
            name=str(user_id),
            seat=f"ID {user_id}",
            algorithm_user_id=user_id,
            profile_features=ProfileFeatures(),
            history_item_ids=self.state.user_train.get(user_id, [])[-5:],
            persona_label="MovieLens LightGCN 用户",
        )
