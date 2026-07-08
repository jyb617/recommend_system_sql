<script setup lang="ts">
import type { Passenger } from '../types/recommendation'

defineProps<{
  passengers: Passenger[]
  modelValue: string
  disabled?: boolean
}>()

defineEmits<{
  'update:modelValue': [value: string]
}>()
</script>

<template>
  <label class="field-label">
    乘客
    <select
      :value="modelValue"
      :disabled="disabled"
      @change="$emit('update:modelValue', ($event.target as HTMLSelectElement).value)"
    >
      <option v-for="passenger in passengers" :key="passenger.id" :value="passenger.id">
        {{ passenger.seat }} · {{ passenger.name }}
      </option>
    </select>
  </label>
</template>
