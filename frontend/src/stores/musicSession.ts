import type { MusicListener, MusicRecommendationResponse } from '../types/recommendation'

export const musicSession = {
  initialized: false,
  locked: false,
  listeners: [] as MusicListener[],
  selectedListenerId: '',
  response: null as MusicRecommendationResponse | null
}
