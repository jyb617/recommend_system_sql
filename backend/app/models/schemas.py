from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ProfileFeatures(BaseModel):
    gender: str | None = None
    age: int | None = None
    occupation: int | None = None
    genre_preferences: list[str] = Field(default_factory=list)


class Passenger(BaseModel):
    id: str
    name: str
    seat: str
    algorithm_user_id: int | None = None
    profile_features: ProfileFeatures = Field(default_factory=ProfileFeatures)
    history_item_ids: list[int] = Field(default_factory=list)
    persona_label: str | None = None


class MediaItem(BaseModel):
    id: str
    title: str
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    original_movie_id: int
    algorithm_item_id: int | None = None


class FoodDiner(BaseModel):
    id: str
    name: str
    seat: str
    allergens: list[str] = Field(default_factory=list)
    favorite_cuisines: list[str] = Field(default_factory=list)
    preference_tags: list[str] = Field(default_factory=list)


class FoodItem(BaseModel):
    id: str
    recipe_id: int
    name: str
    cuisine: str
    tags: list[str] = Field(default_factory=list)
    nutrition: list[float] = Field(default_factory=list)
    description: str | None = None
    ingredients: list[str] = Field(default_factory=list)
    allergens: list[str] = Field(default_factory=list)
    calories: int | None = None
    image_seed: str
    source_dataset: str = "Food.com Recipes and Interactions"


class FoodRecommendationResponse(BaseModel):
    diner: FoodDiner
    items: list[FoodItem]
    filtered_allergens: list[str] = Field(default_factory=list)


class MusicListener(BaseModel):
    id: str
    name: str
    seat: str
    preferred_genres: list[str] = Field(default_factory=list)
    history_song_ids: list[str] = Field(default_factory=list)


class MusicItem(BaseModel):
    id: str
    track_id: str
    title: str
    artist: str
    album: str | None = None
    genres: list[str] = Field(default_factory=list)
    duration_seconds: int
    image_seed: str
    source_dataset: str = "Spotify Dataset 114k Songs"


class MusicRecommendationResponse(BaseModel):
    listener: MusicListener
    items: list[MusicItem]


class FallbackDatasetStatus(BaseModel):
    domain: str
    dataset_name: str
    dataset_path: str
    raw_data_exists: bool
    using_fallback: bool
    model_available: bool = False
    catalog_size: int = 0
    profile_count: int = 0
    interaction_count: int = 0
    reasons: list[str] = Field(default_factory=list)


class TopNDebugItem(BaseModel):
    title: str
    confidence: float
    hit: bool = False
    score: float | None = None
    categories: list[str] = Field(default_factory=list)
    category_hit: bool = False


class FallbackEvaluationRow(BaseModel):
    profile_id: str
    profile_name: str
    blocked: list[str] = Field(default_factory=list)
    target_titles: list[str] = Field(default_factory=list)
    recommended_titles: list[str] = Field(default_factory=list)
    topn_items: list[TopNDebugItem] = Field(default_factory=list)
    filtered_count: int = 0
    hit_count: int = 0
    category_hit_count: int = 0
    category_hit_rate: float = 0.0
    precision_at_k: float = 0.0
    accuracy_at_k: float = 0.0


class FallbackEvaluationResponse(BaseModel):
    status: FallbackDatasetStatus
    rows: list[FallbackEvaluationRow] = Field(default_factory=list)


class ModelStatus(BaseModel):
    algorithm_name: str = "lightgcn"
    raw_data_exists: bool
    processed_data_exists: bool = False
    model_artifact_exists: bool = False
    checkpoint_exists: bool = False
    model_loaded: bool
    fallback_enabled: bool
    device: str
    processed_data_path: str = ""
    model_artifact_path: str | None = None
    checkpoint_path: str | None = None
    reasons: list[str] = Field(default_factory=list)
    tie_break: str = "none"
    eval_batch_size: int = 0
    usernum: int | None = None
    itemnum: int | None = None
    feature_dim: int | None = None
    user_split_counts: dict[str, int] = Field(default_factory=dict)
    missing_keys_count: int | None = None
    unexpected_keys_count: int | None = None


RecommendationSource = Literal["lightgcn_model", "fallback"]
StartType = Literal["lightgcn", "fallback"]


class RecommendationItem(BaseModel):
    id: str
    title: str
    year: int | None = None
    genres: list[str] = Field(default_factory=list)
    original_movie_id: int
    algorithm_item_id: int | None = None
    score: float | None = None
    confidence: float
    source: RecommendationSource
    reason: str


class DebugScore(BaseModel):
    algorithm_item_id: int | None = None
    original_movie_id: int | None = None
    title: str | None = None
    score: float | None = None
    confidence: float | None = None
    mapped: bool = True


class DebugTrace(BaseModel):
    source: RecommendationSource
    start_type: StartType
    reasons: list[str] = Field(default_factory=list)
    input_algorithm_user_id: int | None = None
    resolved_user_id: int | None = None
    id_resolution: str | None = None
    used_history_item_ids: list[int] = Field(default_factory=list)
    filtered_seen_movie_ids: list[int] = Field(default_factory=list)
    score_range: dict[str, float] | None = None
    raw_scores: list[DebugScore] = Field(default_factory=list)
    extra: dict[str, Any] = Field(default_factory=dict)


class RecommendationResponse(BaseModel):
    items: list[RecommendationItem]
    source: RecommendationSource
    start_type: StartType
    model_status: ModelStatus
    debug_trace: DebugTrace


class InferenceRequest(BaseModel):
    algorithm_user_id: int | None = None
    profile_features: ProfileFeatures | None = None
    history_item_ids: list[int] = Field(default_factory=list)
    top_k: int = Field(default=10, ge=1, le=50)
    force_cold_start: bool = False


class GenreStats(BaseModel):
    genres: dict[str, int] = Field(default_factory=dict)
    top_genres: list[str] = Field(default_factory=list)


class EvaluationMetrics(BaseModel):
    accuracy_at_k: float = 0.0
    hit_at_k: float = 0.0
    precision_at_k: float = 0.0
    recall_at_k: float = 0.0
    ndcg_at_k: float = 0.0
    hr_at_k: float = 0.0
    target_rank: int | None = None
    target_ranks: list[int] = Field(default_factory=list)
    target_count: int = 0
    hit_count: int = 0
    target_hit: bool = False
    category_hit_count: int = 0
    category_hit_rate: float = 0.0


class FallbackComparison(BaseModel):
    fallback_rank: int | None = None
    fallback_target_ranks: list[int] = Field(default_factory=list)
    fallback_hit: bool = False
    fallback_hit_count: int = 0
    fallback_precision_at_k: float = 0.0
    fallback_recall_at_k: float = 0.0
    rank_delta: int | None = None
    ndcg_delta: float | None = None
    model_better_than_fallback: bool | None = None


class EvaluationResponse(BaseModel):
    passenger_id: str
    algorithm_user_id: int | None = None
    resolved_user_id: int | None = None
    available: bool
    reasons: list[str] = Field(default_factory=list)
    top_k: int
    source: RecommendationSource
    start_type: StartType
    target_item: RecommendationItem | None = None
    target_items: list[RecommendationItem] = Field(default_factory=list)
    metrics: EvaluationMetrics = Field(default_factory=EvaluationMetrics)
    fallback_comparison: FallbackComparison = Field(default_factory=FallbackComparison)
    genre_overlap_score: float = 0.0
    history_genres: GenreStats = Field(default_factory=GenreStats)
    recommendation_genres: GenreStats = Field(default_factory=GenreStats)
    model_recommendations: list[RecommendationItem] = Field(default_factory=list)
    fallback_recommendations: list[RecommendationItem] = Field(default_factory=list)
    diagnosis: str


class EvaluationBatchSummary(BaseModel):
    evaluated_users: int = 0
    available_users: int = 0
    avg_accuracy_at_k: float = 0.0
    avg_precision_at_k: float = 0.0
    avg_recall_at_k: float = 0.0
    avg_ndcg_at_k: float = 0.0
    avg_hr_at_k: float = 0.0
    avg_genre_overlap_score: float = 0.0
    avg_category_hit_rate: float = 0.0
    model_better_count: int = 0


class EvaluationBatchResponse(BaseModel):
    top_k: int
    model_status: ModelStatus
    summary: EvaluationBatchSummary
    rows: list[EvaluationResponse] = Field(default_factory=list)


class TrainingMetricRow(BaseModel):
    label: str
    mode: str
    target: str
    metrics: dict[str, float] = Field(default_factory=dict)


class TrainingMetricsResponse(BaseModel):
    available: bool
    reasons: list[str] = Field(default_factory=list)
    model_status: ModelStatus
    tie_break: str
    eval_batch_size: int
    rows: list[TrainingMetricRow] = Field(default_factory=list)
