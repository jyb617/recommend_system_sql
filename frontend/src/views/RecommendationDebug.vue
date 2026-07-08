<script setup lang="ts">
import { computed, onMounted, ref } from 'vue'
import {
  getHealth,
  getRecommendationEvaluationSample,
  getTrainingMetrics
} from '../api/recommendations'
import type {
  EvaluationBatchResponse,
  EvaluationResponse,
  ModelStatus,
  RecommendationItem,
  TrainingMetricsResponse
} from '../types/recommendation'
import StatusBadge from '../components/StatusBadge.vue'

const status = ref<ModelStatus | null>(null)
const sample = ref<EvaluationBatchResponse | null>(null)
const trainingMetrics = ref<TrainingMetricsResponse | null>(null)
const loading = ref(false)
const progress = ref(0)
const error = ref('')
let progressTimer: number | undefined

const currentStatus = computed(() => sample.value?.model_status ?? status.value)

function percent(value: number | undefined | null) {
  return `${Math.round((value ?? 0) * 100)}%`
}

function metric(row: Record<string, number> | undefined, key: string) {
  return row?.[key] ?? 0
}

function targetTitles(row: EvaluationResponse) {
  return row.target_items.map((item) => item.title).join(' / ') || '-'
}

function topNItems(row: EvaluationResponse) {
  const targetIds = new Set(row.target_items.map((item) => item.original_movie_id))
  const targetGenres = new Set(row.target_items.flatMap((item) => item.genres).map((genre) => genre.toLowerCase()))
  return row.model_recommendations.map((item: RecommendationItem) => {
    const categoryHit = item.genres.some((genre) => targetGenres.has(genre.toLowerCase()))
    return {
      title: item.title,
      confidence: item.confidence,
      hit: targetIds.has(item.original_movie_id),
      categoryHit,
      categories: item.genres
    }
  })
}

function pillClass(item: { hit: boolean; categoryHit: boolean }) {
  return ['topn-pill', item.hit ? 'hit' : item.categoryHit ? 'category-hit' : 'miss']
}

function hitLabel(item: { hit: boolean; categoryHit: boolean }) {
  if (item.hit) return '命中'
  if (item.categoryHit) return '类别命中'
  return '未命中'
}

function startProgress() {
  window.clearInterval(progressTimer)
  progress.value = 8
  progressTimer = window.setInterval(() => {
    progress.value = Math.min(progress.value + Math.max(1, Math.round((95 - progress.value) * 0.18)), 95)
  }, 180)
}

function finishProgress() {
  window.clearInterval(progressTimer)
  progress.value = 100
  window.setTimeout(() => {
    if (!loading.value) progress.value = 0
  }, 350)
}

async function loadData() {
  loading.value = true
  error.value = ''
  startProgress()
  try {
    const [statusResult, trainingResult, sampleResult] = await Promise.all([
      getHealth(),
      getTrainingMetrics(),
      getRecommendationEvaluationSample(20, 10, 5)
    ])
    status.value = statusResult
    trainingMetrics.value = trainingResult
    sample.value = sampleResult
  } catch (err) {
    error.value = err instanceof Error ? err.message : String(err)
  } finally {
    loading.value = false
    finishProgress()
  }
}

onMounted(loadData)
</script>

<template>
  <main class="page-shell">
    <section class="hero-band compact">
      <div>
        <p class="eyebrow">MovieLens 1M</p>
        <h1>影视推荐检测</h1>
      </div>
      <StatusBadge
        v-if="currentStatus"
        :label="currentStatus.model_loaded ? 'LightGCN 已加载' : 'fallback'"
        :tone="currentStatus.model_loaded ? 'model' : 'fallback'"
      />
    </section>

    <section v-if="loading" class="progress-panel">
      <div class="progress-head">
        <strong>推荐中</strong>
        <span>{{ progress }}%</span>
      </div>
      <div class="recommend-progress"><span :style="{ width: `${progress}%` }"></span></div>
    </section>
    <p v-if="error" class="error-text">{{ error }}</p>

    <section v-if="currentStatus" class="content-section">
      <div class="section-head">
        <h2>数据与模型状态</h2>
        <div class="badge-row">
          <StatusBadge :label="currentStatus.model_loaded ? 'LightGCN' : 'fallback'" :tone="currentStatus.model_loaded ? 'model' : 'fallback'" />
          <StatusBadge label="Precision@N" tone="neutral" />
        </div>
      </div>

      <div class="metric-grid">
        <div class="metric-card"><span>raw data</span><strong>{{ currentStatus.raw_data_exists ? 'ok' : 'missing' }}</strong></div>
        <div class="metric-card"><span>movies</span><strong>{{ currentStatus.itemnum ?? '-' }}</strong></div>
        <div class="metric-card"><span>users</span><strong>{{ currentStatus.usernum ?? '-' }}</strong></div>
        <div class="metric-card"><span>embedding dim</span><strong>{{ currentStatus.feature_dim ?? '-' }}</strong></div>
        <div class="metric-card"><span>model</span><strong>{{ currentStatus.model_loaded ? 'loaded' : 'empty' }}</strong></div>
        <div class="metric-card"><span>accuracy</span><strong>Precision@N</strong></div>
      </div>
    </section>

    <section v-if="trainingMetrics" class="content-section">
      <div class="section-head">
        <h2>离线训练指标</h2>
        <StatusBadge :label="trainingMetrics.available ? '可评估' : '不可评估'" :tone="trainingMetrics.available ? 'model' : 'warn'" />
      </div>

      <div class="training-table">
        <div class="training-row header">
          <span>口径</span>
          <span>Hit@10</span>
          <span>Precision@10</span>
          <span>Recall@10</span>
          <span>NDCG@10</span>
          <span>评估用户</span>
        </div>
        <div v-for="row in trainingMetrics.rows" :key="`${row.target}-${row.mode}`" class="training-row">
          <strong>{{ row.label }}</strong>
          <span>{{ percent(metric(row.metrics, 'Hit@10')) }}</span>
          <span>{{ percent(metric(row.metrics, 'Precision@10')) }}</span>
          <span>{{ percent(metric(row.metrics, 'Recall@10')) }}</span>
          <span>{{ metric(row.metrics, 'NDCG@10').toFixed(3) }}</span>
          <span>{{ metric(row.metrics, 'EvaluatedUsers') }}</span>
        </div>
      </div>
    </section>

    <section v-if="sample" class="content-section">
      <div class="section-head">
        <h2>TopN 命中与置信度</h2>
      </div>

      <div class="metric-grid">
        <div class="metric-card"><span>测试用户</span><strong>{{ sample.summary.evaluated_users }}</strong></div>
        <div class="metric-card"><span>可评估用户</span><strong>{{ sample.summary.available_users }}</strong></div>
        <div class="metric-card"><span>样本 Precision@10</span><strong>{{ percent(sample.summary.avg_precision_at_k) }}</strong></div>
        <div class="metric-card"><span>样本 Recall@10</span><strong>{{ percent(sample.summary.avg_recall_at_k) }}</strong></div>
        <div class="metric-card"><span>类别命中率</span><strong>{{ percent(sample.summary.avg_category_hit_rate) }}</strong></div>
        <div class="metric-card"><span>展示用户</span><strong>{{ sample.rows.length }}</strong></div>
      </div>

      <div class="eval-table">
        <div class="eval-row domain-row category-row header">
          <span>乘客</span>
          <span>验证目标</span>
          <span>命中</span>
          <span>Precision@10</span>
          <span>类别命中率</span>
          <span>TopN 推荐 / 置信度 / 命中</span>
        </div>
        <div v-for="row in sample.rows" :key="row.passenger_id" class="eval-row domain-row category-row">
          <span>ID {{ row.algorithm_user_id ?? row.passenger_id }}</span>
          <span class="truncate">{{ targetTitles(row) }}</span>
          <span>{{ row.metrics.hit_count }}/{{ topNItems(row).length }}</span>
          <span>{{ percent(row.metrics.precision_at_k) }}</span>
          <span>{{ row.metrics.category_hit_count }}/{{ topNItems(row).length }} · {{ percent(row.metrics.category_hit_rate) }}</span>
          <span class="topn-stack">
            <span v-for="item in topNItems(row)" :key="item.title" :class="pillClass(item)">
              {{ item.title }} · {{ percent(item.confidence) }} · {{ hitLabel(item) }}
            </span>
          </span>
        </div>
      </div>
    </section>
  </main>
</template>
