import type { Passenger, RecommendationResponse } from '../types/recommendation'

export const recommendationSession = {
  initialized: false,
  locked: false,
  passengers: [] as Passenger[],
  selectedPassengerId: '',
  response: null as RecommendationResponse | null
}
