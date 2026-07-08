<script setup lang="ts">
defineProps<{
  label: string
  tone?: 'model' | 'fallback' | 'warm' | 'cold' | 'neutral' | 'warn'
}>()
</script>

<template>
  <span class="status-badge" :class="`tone-${tone ?? 'neutral'}`">{{ label }}</span>
</template>
