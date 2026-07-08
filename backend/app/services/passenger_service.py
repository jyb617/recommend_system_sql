from __future__ import annotations

import json
from pathlib import Path

from app.models.schemas import Passenger


class PassengerService:
    def __init__(self, data_path: Path):
        self.data_path = data_path
        self._passengers: list[Passenger] | None = None

    def list_passengers(self) -> list[Passenger]:
        if self._passengers is None:
            self._passengers = self._load()
        return self._passengers

    def get_passenger(self, passenger_id: str) -> Passenger | None:
        return next((p for p in self.list_passengers() if p.id == passenger_id), None)

    def _load(self) -> list[Passenger]:
        if not self.data_path.exists():
            return []
        data = json.loads(self.data_path.read_text(encoding="utf-8"))
        return [Passenger(**item) for item in data]

