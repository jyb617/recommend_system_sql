<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { getPassengerRecommendations, getPassengers } from '../api/recommendations'
import type { Passenger, RecommendationResponse } from '../types/recommendation'
import PassengerSelector from '../components/PassengerSelector.vue'
import RecommendationCard from '../components/RecommendationCard.vue'
import { recommendationSession } from '../stores/recommendationSession'

const passengers = ref<Passenger[]>([])
const selectedPassengerId = ref('')
const response = ref<RecommendationResponse | null>(null)
const locked = ref(false)
const loading = ref(false)
const error = ref('')

async function loadRecommendation() {
  if (!selectedPassengerId.value) return
  loading.value = true
  error.value = ''
  try {
    response.value = await getPassengerRecommendations(selectedPassengerId.value, 10)
    recommendationSession.response = response.value
    recommendationSession.selectedPassengerId = selectedPassengerId.value
    recommendationSession.locked = true
    locked.value = true
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
}

async function selectPassenger(passengerId: string) {
  if (locked.value) return
  selectedPassengerId.value = passengerId
  recommendationSession.selectedPassengerId = passengerId
  await loadRecommendation()
}

onMounted(async () => {
  if (recommendationSession.initialized) {
    passengers.value = recommendationSession.passengers
    selectedPassengerId.value = recommendationSession.selectedPassengerId
    response.value = recommendationSession.response
    locked.value = recommendationSession.locked
    return
  }

  passengers.value = await getPassengers()
  selectedPassengerId.value = passengers.value[0]?.id ?? ''
  recommendationSession.initialized = true
  recommendationSession.passengers = passengers.value
  recommendationSession.selectedPassengerId = selectedPassengerId.value
  await loadRecommendation()
})
</script>

<template>
  <main class="page-shell">
    <section class="hero-band compact">
      <div>
        <p class="eyebrow">cabin-rec-demo</p>
        <h1>乘客电影推荐</h1>
      </div>
      <PassengerSelector
        v-if="passengers.length"
        :model-value="selectedPassengerId"
        :passengers="passengers"
        :disabled="locked"
        @update:model-value="selectPassenger"
      />
    </section>

    <section class="content-section">
      <div class="section-head">
        <h2>Top 推荐</h2>
      </div>

      <p v-if="loading" class="muted">正在生成推荐...</p>
      <p v-if="error" class="error-text">{{ error }}</p>
      <div v-if="response" class="recommendation-list">
        <RecommendationCard
          v-for="(item, index) in response.items"
          :key="`${item.id}-${index}`"
          :item="item"
          :rank="index + 1"
        />
      </div>
    </section>
  </main>
</template>
