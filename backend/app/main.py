from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.models.schemas import ModelStatus
from app.routers import catalog, debug, food, music, recommendations
from app.services.container import get_recommender


app = FastAPI(title="cabin-rec-demo", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(catalog.router)
app.include_router(recommendations.router)
app.include_router(food.router)
app.include_router(music.router)
app.include_router(debug.router)


@app.get("/api/health", response_model=ModelStatus)
def health() -> ModelStatus:
    return get_recommender().status()
