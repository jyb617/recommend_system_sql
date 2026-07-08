<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { getMediaCatalog } from '../api/recommendations'
import type { MediaItem } from '../types/recommendation'
import { demoPosterUrl } from '../utils/poster'

const route = useRoute()
const media = ref<MediaItem | null>(null)
const loading = ref(true)
const error = ref('')

const movieId = computed(() => Number(route.params.movieId))

onMounted(async () => {
  loading.value = true
  error.value = ''
  try {
    const catalog = await getMediaCatalog()
    media.value = catalog.find((item) => item.original_movie_id === movieId.value) ?? null
    if (!media.value) {
      error.value = '未找到电影详情'
    }
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
})
</script>

<template>
  <main class="page-shell">
    <RouterLink class="back-link" to="/passenger">返回推荐</RouterLink>

    <p v-if="loading" class="muted">正在加载电影详情...</p>
    <p v-else-if="error" class="error-text">{{ error }}</p>

    <section v-else-if="media" class="movie-detail">
      <img class="movie-detail-poster" :src="demoPosterUrl(media)" :alt="media.title" />
      <div class="movie-detail-main">
        <p class="eyebrow">MovieLens #{{ media.original_movie_id }}</p>
        <h1>{{ media.title }}</h1>
        <p v-if="media.year" class="movie-detail-year">{{ media.year }}</p>
        <div class="movie-detail-genres">
          <span v-for="genre in media.genres" :key="genre">{{ genre }}</span>
        </div>
      </div>
    </section>
  </main>
</template>
