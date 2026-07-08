import { createRouter, createWebHistory } from 'vue-router'
import PassengerRecommendations from '../views/PassengerRecommendations.vue'
import RecommendationDebug from '../views/RecommendationDebug.vue'
import MovieDetails from '../views/MovieDetails.vue'
import FoodRecommendations from '../views/FoodRecommendations.vue'
import FoodDetails from '../views/FoodDetails.vue'
import FoodDebug from '../views/FoodDebug.vue'
import MusicRecommendations from '../views/MusicRecommendations.vue'
import MusicDetails from '../views/MusicDetails.vue'
import MusicDebug from '../views/MusicDebug.vue'

const router = createRouter({
  history: createWebHistory(),
  routes: [
    { path: '/', redirect: '/passenger' },
    { path: '/passenger', component: PassengerRecommendations },
    { path: '/food', component: FoodRecommendations },
    { path: '/food/:foodId', component: FoodDetails },
    { path: '/food-debug', component: FoodDebug },
    { path: '/music', component: MusicRecommendations },
    { path: '/music-debug', component: MusicDebug },
    { path: '/movies/:movieId', component: MovieDetails },
    { path: '/music/:songId', component: MusicDetails },
    { path: '/debug', component: RecommendationDebug },
    { path: '/:pathMatch(.*)*', redirect: '/passenger' }
  ]
})

export default router
