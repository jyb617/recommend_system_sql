import { apiGet, apiPost } from './client'
import type {
  DebugTrace,
  EvaluationBatchResponse,
  EvaluationResponse,
  FallbackDatasetStatus,
  FallbackEvaluationResponse,
  FoodDiner,
  FoodItem,
  FoodRecommendationResponse,
  InferenceRequest,
  MediaItem,
  ModelStatus,
  MusicItem,
  MusicListener,
  MusicRecommendationResponse,
  Passenger,
  RecommendationResponse,
  TrainingMetricsResponse
} from '../types/recommendation'

export const getHealth = () => apiGet<ModelStatus>('/api/health')
export const getPassengers = () => apiGet<Passenger[]>('/api/passengers')
export const getMediaCatalog = () => apiGet<MediaItem[]>('/api/catalog/media')

export const getPassengerRecommendations = (passengerId: string, topK = 10) =>
  apiPost<RecommendationResponse>(`/api/recommendations/${passengerId}?top_k=${topK}`)

export const inferRecommendations = (request: InferenceRequest) =>
  apiPost<RecommendationResponse>('/api/recommendations/infer', request)

export const getRecommendationDebug = (passengerId: string, topK = 10) =>
  apiGet<DebugTrace>(`/api/debug/recommender/${passengerId}?top_k=${topK}`)

export const getRecommendationEvaluation = (passengerId: string, topK = 10) =>
  apiGet<EvaluationResponse>(`/api/debug/evaluate/${passengerId}?top_k=${topK}`)

export const getRecommendationEvaluationSample = (sampleSize = 20, topK = 10, resultSize = 5) =>
  apiGet<EvaluationBatchResponse>(
    `/api/debug/evaluate-sample?sample_size=${sampleSize}&top_k=${topK}&result_size=${resultSize}`
  )

export const getTrainingMetrics = () =>
  apiGet<TrainingMetricsResponse>('/api/debug/training-metrics')

export const getFoodDiners = () => apiGet<FoodDiner[]>('/api/food/diners')
export const getFoodCatalog = () => apiGet<FoodItem[]>('/api/food/catalog')
export const getFoodStatus = () => apiGet<FallbackDatasetStatus>('/api/food/status')
export const getFoodEvaluationSample = (sampleSize = 20, topK = 10, resultSize = 5) =>
  apiGet<FallbackEvaluationResponse>(
    `/api/food/debug/evaluate-sample?sample_size=${sampleSize}&top_k=${topK}&result_size=${resultSize}`
  )
export const getFoodRecommendations = (dinerId: string, topK = 10) =>
  apiPost<FoodRecommendationResponse>(`/api/food/recommendations/${dinerId}?top_k=${topK}`)

export const getMusicListeners = () => apiGet<MusicListener[]>('/api/music/listeners')
export const getMusicCatalog = () => apiGet<MusicItem[]>('/api/music/catalog')
export const getMusicStatus = () => apiGet<FallbackDatasetStatus>('/api/music/status')
export const getMusicEvaluationSample = (sampleSize = 20, topK = 10, resultSize = 5) =>
  apiGet<FallbackEvaluationResponse>(
    `/api/music/debug/evaluate-sample?sample_size=${sampleSize}&top_k=${topK}&result_size=${resultSize}`
  )
export const getMusicRecommendations = (listenerId: string, topK = 10) =>
  apiPost<MusicRecommendationResponse>(`/api/music/recommendations/${listenerId}?top_k=${topK}`)
