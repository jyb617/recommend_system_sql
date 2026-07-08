<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { getFoodDiners, getFoodRecommendations } from '../api/recommendations'
import type { FoodDiner, FoodRecommendationResponse } from '../types/recommendation'
import { demoFoodImageUrl } from '../utils/poster'
import { foodSession } from '../stores/foodSession'

const diners = ref<FoodDiner[]>([])
const selectedDinerId = ref('')
const response = ref<FoodRecommendationResponse | null>(null)
const locked = ref(false)
const loading = ref(false)
const error = ref('')

const allergyText = computed(() => response.value?.filtered_allergens.join('、') || '无')

function randomId<T extends { id: string }>(items: T[]) {
  if (!items.length) return ''
  return items[Math.floor(Math.random() * items.length)].id
}

async function loadRecommendation() {
  if (!selectedDinerId.value) return
  loading.value = true
  error.value = ''
  try {
    response.value = await getFoodRecommendations(selectedDinerId.value, 10)
    foodSession.response = response.value
    foodSession.selectedDinerId = selectedDinerId.value
    foodSession.locked = true
    locked.value = true
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
  }
}

async function selectDiner(dinerId: string) {
  if (locked.value) return
  selectedDinerId.value = dinerId
  foodSession.selectedDinerId = dinerId
  await loadRecommendation()
}

onMounted(async () => {
  if (foodSession.initialized) {
    diners.value = foodSession.diners
    selectedDinerId.value = foodSession.selectedDinerId
    response.value = foodSession.response
    locked.value = foodSession.locked
    return
  }

  diners.value = await getFoodDiners()
  selectedDinerId.value = randomId(diners.value)
  foodSession.initialized = true
  foodSession.diners = diners.value
  foodSession.selectedDinerId = selectedDinerId.value
  await loadRecommendation()
})
</script>

<template>
  <main class="page-shell">
    <section class="hero-band compact">
      <div>
        <p class="eyebrow">Food.com Recipes and Interactions</p>
        <h1>餐食推荐</h1>
      </div>
      <label class="field-label">
        食客
        <select :value="selectedDinerId" :disabled="locked" @change="selectDiner(($event.target as HTMLSelectElement).value)">
          <option v-for="diner in diners" :key="diner.id" :value="diner.id">
            {{ diner.seat }} · {{ diner.name }}
          </option>
        </select>
      </label>
    </section>

    <section class="content-section">
      <div class="section-head">
        <h2>Top 推荐</h2>
      </div>
      <p v-if="response" class="allergy-note">已避开过敏原：{{ allergyText }}</p>
      <p v-if="loading" class="muted">正在生成餐食推荐...</p>
      <p v-if="error" class="error-text">{{ error }}</p>

      <div v-if="response" class="recommendation-list food-list">
        <RouterLink v-for="item in response.items" :key="item.id" class="recommendation-card" :to="`/food/${item.id}`">
          <img class="food-image" :src="demoFoodImageUrl(item.image_seed)" :alt="item.name" loading="lazy" />
          <div class="movie-title">{{ item.name }}</div>
        </RouterLink>
      </div>
    </section>
  </main>
</template>
