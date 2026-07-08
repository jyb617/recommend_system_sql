<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { getMusicCatalog } from '../api/recommendations'
import type { MusicItem } from '../types/recommendation'
import { demoMusicCoverUrl } from '../utils/poster'

const route = useRoute()
const music = ref<MusicItem | null>(null)
const loading = ref(true)
const error = ref('')
const playing = ref(false)
const progress = ref(0)
let timer: number | undefined

const currentTime = computed(() => Math.round((music.value?.duration_seconds ?? 0) * progress.value / 100))
const genreText = computed(() => music.value?.genres.join(', ') || '未知')

function formatTime(seconds: number) {
  const min = Math.floor(seconds / 60)
  const sec = seconds % 60
  return `${min}:${sec.toString().padStart(2, '0')}`
}

function stopTimer() {
  if (timer !== undefined) {
    window.clearInterval(timer)
    timer = undefined
  }
}

function togglePlay() {
  if (!music.value) return
  playing.value = !playing.value
  stopTimer()
  if (playing.value) {
    timer = window.setInterval(() => {
      progress.value = Math.min(progress.value + 0.8, 100)
      if (progress.value >= 100) {
        playing.value = false
        stopTimer()
      }
    }, 500)
  }
}

function updateProgress(value: string) {
  progress.value = Number(value)
}

onMounted(async () => {
  loading.value = true
  error.value = ''
  try {
    const catalog = await getMusicCatalog()
    music.value = catalog.find((item) => item.id === String(route.params.songId)) ?? null
    if (!music.value) {
      error.value = '未找到音乐详情'
    }
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
})

onBeforeUnmount(stopTimer)
</script>

<template>
  <main class="page-shell">
    <RouterLink class="back-link" to="/music">返回推荐</RouterLink>

    <p v-if="loading" class="muted">正在加载音乐详情...</p>
    <p v-else-if="error" class="error-text">{{ error }}</p>

    <section v-else-if="music" class="music-detail">
      <img class="music-detail-cover" :src="demoMusicCoverUrl(music.image_seed)" :alt="music.title" />
      <div class="movie-detail-main">
        <h1>{{ music.title }}</h1>
        <p class="movie-detail-year">{{ music.artist }}<span v-if="music.album"> · {{ music.album }}</span></p>

        <div class="detail-facts">
          <div>
            <span>歌曲名称</span>
            <strong>{{ music.title }}</strong>
          </div>
          <div>
            <span>作者</span>
            <strong>{{ music.artist }}</strong>
          </div>
          <div>
            <span>歌曲种类</span>
            <strong>{{ genreText }}</strong>
          </div>
        </div>

        <div class="player-panel">
          <button class="play-button" type="button" @click="togglePlay">
            {{ playing ? '暂停' : '播放' }}
          </button>
          <input
            class="progress-slider"
            type="range"
            min="0"
            max="100"
            step="1"
            :value="progress"
            @input="updateProgress(($event.target as HTMLInputElement).value)"
          />
          <div class="time-row">
            <span>{{ formatTime(currentTime) }}</span>
            <span>{{ formatTime(music.duration_seconds) }}</span>
          </div>
        </div>
      </div>
    </section>
  </main>
</template>
