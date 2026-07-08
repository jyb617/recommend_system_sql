<script setup lang="ts">
import { onMounted, ref } from 'vue'
import { getMusicEvaluationSample, getMusicStatus } from '../api/recommendations'
import type { FallbackDatasetStatus, FallbackEvaluationResponse, TopNDebugItem } from '../types/recommendation'
import StatusBadge from '../components/StatusBadge.vue'

const status = ref<FallbackDatasetStatus | null>(null)
const sample = ref<FallbackEvaluationResponse | null>(null)
const loading = ref(false)
const progress = ref(0)
const error = ref('')
let progressTimer: number | undefined

function percent(value: number | undefined | null) {
  return `${Math.round((value ?? 0) * 100)}%`
}

function pillClass(item: TopNDebugItem) {
  return ['topn-pill', item.hit ? 'hit' : item.category_hit ? 'category-hit' : 'miss']
}

function hitLabel(item: TopNDebugItem) {
  if (item.hit) return '命中'
  if (item.category_hit) return '类别命中'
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
    const [statusResult, sampleResult] = await Promise.all([
      getMusicStatus(),
      getMusicEvaluationSample(20, 10, 5)
    ])
    status.value = statusResult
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
        <p class="eyebrow">Million Song Dataset Taste Profile</p>
        <h1>音乐推荐检测</h1>
      </div>
      <StatusBadge
        v-if="status"
        :label="status.model_available ? 'LightGCN 已加载' : 'fallback'"
        :tone="status.model_available ? 'model' : 'fallback'"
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

    <section v-if="status" class="content-section">
      <div class="section-head">
        <h2>数据与模型状态</h2>
        <div class="badge-row">
          <StatusBadge :label="status.model_available ? 'LightGCN' : 'fallback'" :tone="status.model_available ? 'model' : 'fallback'" />
          <StatusBadge label="Precision@N" tone="neutral" />
        </div>
      </div>

      <div class="metric-grid">
        <div class="metric-card"><span>raw data</span><strong>{{ status.raw_data_exists ? 'ok' : 'missing' }}</strong></div>
        <div class="metric-card"><span>catalog</span><strong>{{ status.catalog_size }}</strong></div>
        <div class="metric-card"><span>users</span><strong>{{ status.profile_count }}</strong></div>
        <div class="metric-card"><span>interactions</span><strong>{{ status.interaction_count }}</strong></div>
        <div class="metric-card"><span>model</span><strong>{{ status.model_available ? 'loaded' : 'empty' }}</strong></div>
        <div class="metric-card"><span>accuracy</span><strong>Precision@N</strong></div>
      </div>
    </section>

    <section v-if="sample" class="content-section">
      <div class="section-head">
        <h2>TopN 命中与置信度</h2>
      </div>
      <div class="eval-table">
        <div class="eval-row domain-row category-row header">
          <span>听众</span>
          <span>验证目标</span>
          <span>命中</span>
          <span>Precision@10</span>
          <span>类别命中率</span>
          <span>TopN 推荐 / 置信度 / 命中</span>
        </div>
        <div v-for="row in sample.rows" :key="row.profile_id" class="eval-row domain-row category-row">
          <span>{{ row.profile_name }}</span>
          <span class="truncate">{{ row.target_titles.join(' / ') || '-' }}</span>
          <span>{{ row.hit_count }}/{{ row.topn_items.length }}</span>
          <span>{{ percent(row.precision_at_k) }}</span>
          <span>{{ row.category_hit_count }}/{{ row.topn_items.length }} · {{ percent(row.category_hit_rate) }}</span>
          <span class="topn-stack">
            <span v-for="item in row.topn_items" :key="item.title" :class="pillClass(item)">
              {{ item.title }} · {{ percent(item.confidence) }} · {{ hitLabel(item) }}
            </span>
          </span>
        </div>
      </div>
    </section>
  </main>
</template>
