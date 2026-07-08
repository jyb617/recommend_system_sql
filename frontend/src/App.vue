<template>
  <div class="app-frame">
    <header class="topbar">
      <RouterLink to="/passenger" class="brand">cabin-rec-demo</RouterLink>
      <nav>
        <RouterLink to="/passenger">乘客推荐</RouterLink>
        <RouterLink to="/food">餐食推荐</RouterLink>
        <RouterLink to="/music">音乐推荐</RouterLink>
        <RouterLink to="/debug">影视检测</RouterLink>
        <RouterLink to="/food-debug">餐食检测</RouterLink>
        <RouterLink to="/music-debug">音乐检测</RouterLink>
      </nav>
    </header>
    <RouterView />
  </div>
</template>
