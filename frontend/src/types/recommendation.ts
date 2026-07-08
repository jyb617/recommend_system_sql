export interface ProfileFeatures {
  gender?: string | null
  age?: number | null
  occupation?: number | null
  genre_preferences: string[]
}

export interface Passenger {
  id: string
  name: string
  seat: string
  algorithm_user_id?: number | null
  profile_features: ProfileFeatures
  history_item_ids: number[]
  persona_label?: string | null
}

export interface MediaItem {
  id: string
  title: string
  year?: number | null
  genres: string[]
  original_movie_id: number
  algorithm_item_id?: number | null
}

export interface FoodDiner {
  id: string
  name: string
  seat: string
  allergens: string[]
  favorite_cuisines: string[]
  preference_tags: string[]
}

export interface FoodItem {
  id: string
  recipe_id: number
  name: string
  cuisine: string
  tags: string[]
  nutrition: number[]
  description?: string | null
  ingredients: string[]
  allergens: string[]
  calories?: number | null
  image_seed: string
  source_dataset: string
}

export interface FoodRecommendationResponse {
  diner: FoodDiner
  items: FoodItem[]
  filtered_allergens: string[]
}

export interface MusicListener {
  id: string
  name: string
  seat: string
  preferred_genres: string[]
  history_song_ids: string[]
}

export interface MusicItem {
  id: string
  track_id: string
  title: string
  artist: string
  album?: string | null
  genres: string[]
  duration_seconds: number
  image_seed: string
  source_dataset: string
}

export interface MusicRecommendationResponse {
  listener: MusicListener
  items: MusicItem[]
}

export interface FallbackDatasetStatus {
  domain: string
  dataset_name: string
  dataset_path: string
  raw_data_exists: boolean
  using_fallback: boolean
  model_available: boolean
  catalog_size: number
  profile_count: number
  interaction_count: number
  reasons: string[]
}

export interface TopNDebugItem {
  title: string
  confidence: number
  hit: boolean
  score?: number | null
  categories: string[]
  category_hit: boolean
}

export interface FallbackEvaluationRow {
  profile_id: string
  profile_name: string
  blocked: string[]
  target_titles: string[]
  recommended_titles: string[]
  topn_items: TopNDebugItem[]
  filtered_count: number
  hit_count: number
  category_hit_count: number
  category_hit_rate: number
  precision_at_k: number
  accuracy_at_k: number
}

export interface FallbackEvaluationResponse {
  status: FallbackDatasetStatus
  rows: FallbackEvaluationRow[]
}

export interface ModelStatus {
  algorithm_name: string
  raw_data_exists: boolean
  processed_data_exists: boolean
  model_artifact_exists: boolean
  checkpoint_exists: boolean
  model_loaded: boolean
  fallback_enabled: boolean
  device: string
  processed_data_path: string
  model_artifact_path?: string | null
  checkpoint_path?: string | null
  reasons: string[]
  tie_break: string
  eval_batch_size: number
  usernum?: number | null
  itemnum?: number | null
  feature_dim?: number | null
  user_split_counts: Record<string, number>
  missing_keys_count?: number | null
  unexpected_keys_count?: number | null
}

export interface RecommendationItem extends MediaItem {
  score?: number | null
  confidence: number
  source: 'lightgcn_model' | 'fallback'
  reason: string
}

export interface DebugScore {
  algorithm_item_id?: number | null
  original_movie_id?: number | null
  title?: string | null
  score?: number | null
  confidence?: number | null
  mapped: boolean
}

export interface DebugTrace {
  source: 'lightgcn_model' | 'fallback'
  start_type: 'lightgcn' | 'fallback'
  reasons: string[]
  input_algorithm_user_id?: number | null
  resolved_user_id?: number | null
  id_resolution?: string | null
  used_history_item_ids: number[]
  filtered_seen_movie_ids: number[]
  score_range?: Record<string, number> | null
  raw_scores: DebugScore[]
  extra: Record<string, unknown>
}

export interface RecommendationResponse {
  items: RecommendationItem[]
  source: 'lightgcn_model' | 'fallback'
  start_type: 'lightgcn' | 'fallback'
  model_status: ModelStatus
  debug_trace: DebugTrace
}

export interface InferenceRequest {
  algorithm_user_id?: number | null
  profile_features?: ProfileFeatures | null
  history_item_ids?: number[]
  top_k?: number
  force_cold_start?: boolean
}

export interface GenreStats {
  genres: Record<string, number>
  top_genres: string[]
}

export interface EvaluationMetrics {
  accuracy_at_k: number
  hit_at_k: number
  precision_at_k: number
  recall_at_k: number
  ndcg_at_k: number
  hr_at_k: number
  target_rank?: number | null
  target_ranks: number[]
  target_count: number
  hit_count: number
  target_hit: boolean
  category_hit_count: number
  category_hit_rate: number
}

export interface FallbackComparison {
  fallback_rank?: number | null
  fallback_target_ranks: number[]
  fallback_hit: boolean
  fallback_hit_count: number
  fallback_precision_at_k: number
  fallback_recall_at_k: number
  rank_delta?: number | null
  ndcg_delta?: number | null
  model_better_than_fallback?: boolean | null
}

export interface EvaluationResponse {
  passenger_id: string
  algorithm_user_id?: number | null
  resolved_user_id?: number | null
  available: boolean
  reasons: string[]
  top_k: number
  source: 'lightgcn_model' | 'fallback'
  start_type: 'lightgcn' | 'fallback'
  target_item?: RecommendationItem | null
  target_items: RecommendationItem[]
  metrics: EvaluationMetrics
  fallback_comparison: FallbackComparison
  genre_overlap_score: number
  history_genres: GenreStats
  recommendation_genres: GenreStats
  model_recommendations: RecommendationItem[]
  fallback_recommendations: RecommendationItem[]
  diagnosis: string
}

export interface EvaluationBatchSummary {
  evaluated_users: number
  available_users: number
  avg_accuracy_at_k: number
  avg_precision_at_k: number
  avg_recall_at_k: number
  avg_ndcg_at_k: number
  avg_hr_at_k: number
  avg_genre_overlap_score: number
  avg_category_hit_rate: number
  model_better_count: number
}

export interface EvaluationBatchResponse {
  top_k: number
  model_status: ModelStatus
  summary: EvaluationBatchSummary
  rows: EvaluationResponse[]
}

export interface TrainingMetricRow {
  label: string
  mode: string
  target: string
  metrics: Record<string, number>
}

export interface TrainingMetricsResponse {
  available: boolean
  reasons: string[]
  model_status: ModelStatus
  tie_break: string
  eval_batch_size: number
  rows: TrainingMetricRow[]
}
