<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import { useRoute } from 'vue-router'
import { getFoodCatalog } from '../api/recommendations'
import type { FoodItem } from '../types/recommendation'
import { demoFoodImageUrl } from '../utils/poster'

const route = useRoute()
const food = ref<FoodItem | null>(null)
const loading = ref(true)
const error = ref('')

const caloriesText = computed(() => {
  if (!food.value?.calories) return '暂无'
  return `${food.value.calories} kcal`
})

const nutritionRows = computed(() => {
  const values = food.value?.nutrition ?? []
  const labels = ['calories', 'total fat', 'sugar', 'sodium', 'protein', 'saturated fat', 'carbs']
  return labels.map((label, index) => ({
    label,
    value: values[index] ?? null
  }))
})

function listText(items: string[]) {
  return items.length ? items.join(', ') : '无'
}

onMounted(async () => {
  loading.value = true
  error.value = ''
  try {
    const catalog = await getFoodCatalog()
    food.value = catalog.find((item) => item.id === String(route.params.foodId)) ?? null
    if (!food.value) {
      error.value = '未找到餐食详情'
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
    <RouterLink class="back-link" to="/food">返回推荐</RouterLink>

    <p v-if="loading" class="muted">正在加载餐食详情...</p>
    <p v-else-if="error" class="error-text">{{ error }}</p>

    <section v-else-if="food" class="food-detail">
      <img class="food-detail-image" :src="demoFoodImageUrl(food.image_seed)" :alt="food.name" />
      <div class="movie-detail-main">
        <h1>{{ food.name }}</h1>

        <div class="detail-facts">
          <div>
            <span>cuisine</span>
            <strong>{{ food.cuisine }}</strong>
          </div>
          <div>
            <span>calories</span>
            <strong>{{ caloriesText }}</strong>
          </div>
          <div>
            <span>allergens</span>
            <strong>{{ listText(food.allergens) }}</strong>
          </div>
        </div>

        <section class="detail-block">
          <h2>Tags</h2>
          <div class="movie-detail-genres">
            <span v-for="tag in food.tags" :key="tag">{{ tag }}</span>
            <span v-if="!food.tags.length">无标签</span>
          </div>
        </section>

        <section class="detail-block">
          <h2>Nutrition</h2>
          <div class="nutrition-grid">
            <div v-for="row in nutritionRows" :key="row.label">
              <span>{{ row.label }}</span>
              <strong>{{ row.value ?? '-' }}</strong>
            </div>
          </div>
        </section>

        <section class="detail-block">
          <h2>Ingredients</h2>
          <div class="ingredient-list">
            <span v-for="ingredient in food.ingredients" :key="ingredient">{{ ingredient }}</span>
            <span v-if="!food.ingredients.length">暂无食材信息</span>
          </div>
        </section>

        <section class="detail-block">
          <h2>Allergens</h2>
          <div class="movie-detail-genres allergen-tags">
            <span v-for="allergen in food.allergens" :key="allergen">{{ allergen }}</span>
            <span v-if="!food.allergens.length">未识别到常见过敏原</span>
          </div>
        </section>
      </div>
    </section>
  </main>
</template>
