<script setup lang="ts">
defineProps<{ genres: string[] }>()
</script>

<template>
  <div class="genre-tags">
    <span v-for="genre in genres" :key="genre">{{ genre }}</span>
  </div>
</template>
