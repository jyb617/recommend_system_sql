<script setup lang="ts">
import type { RecommendationItem } from '../types/recommendation'
import { demoPosterUrl } from '../utils/poster'

defineProps<{ item: RecommendationItem; rank: number }>()
</script>

<template>
  <RouterLink class="recommendation-card" :to="`/movies/${item.original_movie_id}`">
    <img class="movie-poster" :src="demoPosterUrl(item)" :alt="item.title" loading="lazy" />
    <div class="movie-title">{{ item.title }}</div>
  </RouterLink>
</template>
