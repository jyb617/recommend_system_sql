import type { MediaItem } from '../types/recommendation'

export function demoPosterUrl(item: Pick<MediaItem, 'original_movie_id'>) {
  return `https://picsum.photos/seed/cabin-rec-${item.original_movie_id}/420/620`
}

export function demoFoodImageUrl(seed: string) {
  return `https://picsum.photos/seed/food-${encodeURIComponent(seed)}/420/320`
}

export function demoMusicCoverUrl(seed: string) {
  return `https://picsum.photos/seed/music-${encodeURIComponent(seed)}/520/520`
}
