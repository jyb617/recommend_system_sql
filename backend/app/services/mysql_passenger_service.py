from __future__ import annotations

from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import selectinload

from app.db.models import PassengerRow
from app.db.session import get_session_factory
from app.models.schemas import Passenger, ProfileFeatures


class MySQLPassengerService:
    """MySQL 版本的乘客服务。

    保持与 PassengerService 相同的方法：list_passengers / get_passenger。
    """

    def __init__(self, data_path: Path | None = None):
        self.data_path = data_path

    def list_passengers(self) -> list[Passenger]:
        session_factory = get_session_factory()
        with session_factory() as session:
            rows = session.scalars(
                select(PassengerRow)
                .options(selectinload(PassengerRow.histories))
                .order_by(PassengerRow.id)
            ).all()
            return [self._to_schema(row) for row in rows]

    def get_passenger(self, passenger_id: str) -> Passenger | None:
        session_factory = get_session_factory()
        with session_factory() as session:
            row = session.scalar(
                select(PassengerRow)
                .options(selectinload(PassengerRow.histories))
                .where(PassengerRow.passenger_code == passenger_id)
            )
            if row is None:
                return None
            return self._to_schema(row)

    @staticmethod
    def _to_schema(row: PassengerRow) -> Passenger:
        return Passenger(
            id=row.passenger_code,
            name=row.name,
            seat=row.seat,
            algorithm_user_id=row.algorithm_user_id,
            profile_features=ProfileFeatures(
                gender=row.gender,
                age=row.age,
                occupation=row.occupation,
                genre_preferences=row.genre_preferences_json or [],
            ),
            history_item_ids=[h.original_movie_id for h in row.histories],
            persona_label=row.persona_label,
        )
