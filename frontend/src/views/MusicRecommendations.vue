<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { getMusicListeners, getMusicRecommendations } from '../api/recommendations'
import type { MusicListener, MusicRecommendationResponse } from '../types/recommendation'
import { demoMusicCoverUrl } from '../utils/poster'
import { musicSession } from '../stores/musicSession'

const listeners = ref<MusicListener[]>([])
const selectedListenerId = ref('')
const response = ref<MusicRecommendationResponse | null>(null)
const locked = ref(false)
const loading = ref(false)
const error = ref('')

function randomId<T extends { id: string }>(items: T[]) {
  if (!items.length) return ''
  return items[Math.floor(Math.random() * items.length)].id
}

async function loadRecommendation() {
  if (!selectedListenerId.value) return
  loading.value = true
  error.value = ''
  try {
    response.value = await getMusicRecommendations(selectedListenerId.value, 10)
    musicSession.response = response.value
    musicSession.selectedListenerId = selectedListenerId.value
    musicSession.locked = true
    locked.value = true
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
}

async function selectListener(listenerId: string) {
  if (locked.value) return
  selectedListenerId.value = listenerId
  musicSession.selectedListenerId = listenerId
  await loadRecommendation()
}

onMounted(async () => {
  if (musicSession.initialized) {
    listeners.value = musicSession.listeners
    selectedListenerId.value = musicSession.selectedListenerId
    response.value = musicSession.response
    locked.value = musicSession.locked
    return
  }

  listeners.value = await getMusicListeners()
  selectedListenerId.value = randomId(listeners.value)
  musicSession.initialized = true
  musicSession.listeners = listeners.value
  musicSession.selectedListenerId = selectedListenerId.value
  await loadRecommendation()
})
</script>

<template>
  <main class="page-shell">
    <section class="hero-band compact">
      <div>
        <p class="eyebrow">Million Song Dataset Taste Profile</p>
        <h1>音乐推荐</h1>
      </div>
      <label class="field-label">
        听众
        <select :value="selectedListenerId" :disabled="locked" @change="selectListener(($event.target as HTMLSelectElement).value)">
          <option v-for="listener in listeners" :key="listener.id" :value="listener.id">
            {{ listener.seat }} · {{ listener.name }}
          </option>
        </select>
      </label>
    </section>

    <section class="content-section">
      <div class="section-head">
        <h2>Top 推荐</h2>
      </div>
      <p v-if="loading" class="muted">正在生成音乐推荐...</p>
      <p v-if="error" class="error-text">{{ error }}</p>

      <div v-if="response" class="recommendation-list music-list">
        <RouterLink v-for="item in response.items" :key="item.id" class="recommendation-card" :to="`/music/${item.id}`">
          <img class="music-cover" :src="demoMusicCoverUrl(item.image_seed)" :alt="item.title" loading="lazy" />
          <div class="movie-title">{{ item.title }}</div>
        </RouterLink>
      </div>
    </section>
  </main>
</template>
