import type { FoodDiner, FoodRecommendationResponse } from '../types/recommendation'

export const foodSession = {
  initialized: false,
  locked: false,
  diners: [] as FoodDiner[],
  selectedDinerId: '',
  response: null as FoodRecommendationResponse | null
}
