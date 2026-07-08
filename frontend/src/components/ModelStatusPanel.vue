<script setup lang="ts">
import type { ModelStatus } from '../types/recommendation'
import StatusBadge from './StatusBadge.vue'

defineProps<{ status: ModelStatus | null }>()
</script>

<template>
  <section class="status-panel">
    <div class="section-head">
      <h2>模型状态</h2>
      <StatusBadge
        v-if="status"
        :label="status.model_loaded ? 'LightGCN 已加载' : 'Fallback 可用'"
        :tone="status.model_loaded ? 'model' : 'fallback'"
      />
    </div>
    <div v-if="status" class="status-grid">
      <div>
        <span>raw data</span>
        <strong>{{ status.raw_data_exists ? 'ok' : 'missing' }}</strong>
      </div>
      <div>
        <span>algorithm</span>
        <strong>{{ status.algorithm_name }}</strong>
      </div>
      <div>
        <span>LightGCN artifact</span>
        <strong>{{ status.model_artifact_exists ? 'ok' : 'runtime' }}</strong>
      </div>
      <div>
        <span>device</span>
        <strong>{{ status.device }}</strong>
      </div>
      <div>
        <span>fallback</span>
        <strong>{{ status.fallback_enabled ? 'enabled' : 'disabled' }}</strong>
      </div>
      <div>
        <span>test users</span>
        <strong>{{ status.user_split_counts.lightgcn_eval_users ?? '-' }}</strong>
      </div>
      <div>
        <span>users / items</span>
        <strong>{{ status.usernum ?? '-' }} / {{ status.itemnum ?? '-' }}</strong>
      </div>
      <div>
        <span>embedding dim</span>
        <strong>{{ status.feature_dim ?? '-' }}</strong>
      </div>
    </div>
    <p v-if="status?.reasons.length" class="status-reasons">{{ status.reasons.join(' · ') }}</p>
  </section>
</template>
