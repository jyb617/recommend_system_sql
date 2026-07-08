from __future__ import annotations

from datetime import datetime

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.dialects.mysql import JSON as MySQLJSON
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.session import Base


class MediaItemRow(Base):
    __tablename__ = "media_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    media_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    release_year: Mapped[int | None] = mapped_column(Integer, nullable=True)
    genres_json: Mapped[list[str]] = mapped_column(MySQLJSON, nullable=False)
    original_movie_id: Mapped[int] = mapped_column(Integer, unique=True, nullable=False)
    algorithm_item_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    __table_args__ = (
        Index("idx_media_original_movie_id", "original_movie_id"),
        Index("idx_media_algorithm_item_id", "algorithm_item_id"),
    )


class PassengerRow(Base):
    __tablename__ = "passengers"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    passenger_code: Mapped[str] = mapped_column(String(64), unique=True, nullable=False)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    seat: Mapped[str] = mapped_column(String(64), nullable=False)
    algorithm_user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    gender: Mapped[str | None] = mapped_column(String(16), nullable=True)
    age: Mapped[int | None] = mapped_column(Integer, nullable=True)
    occupation: Mapped[int | None] = mapped_column(Integer, nullable=True)
    genre_preferences_json: Mapped[list[str]] = mapped_column(MySQLJSON, nullable=False)
    persona_label: Mapped[str | None] = mapped_column(String(255), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    histories: Mapped[list[PassengerHistoryRow]] = relationship(
        back_populates="passenger", cascade="all, delete-orphan"
    )

    __table_args__ = (Index("idx_passenger_algorithm_user_id", "algorithm_user_id"),)


class PassengerHistoryRow(Base):
    __tablename__ = "passenger_histories"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    passenger_id: Mapped[int] = mapped_column(ForeignKey("passengers.id", ondelete="CASCADE"), nullable=False)
    original_movie_id: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(64), default="imported")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    passenger: Mapped[PassengerRow] = relationship(back_populates="histories")

    __table_args__ = (Index("idx_history_passenger", "passenger_id"),)


class UserRatingRow(Base):
    __tablename__ = "user_ratings"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    algorithm_user_id: Mapped[int] = mapped_column(Integer, nullable=False)
    original_movie_id: Mapped[int] = mapped_column(Integer, nullable=False)
    rating: Mapped[float] = mapped_column(Float, nullable=False)
    rating_timestamp: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_positive: Mapped[bool] = mapped_column(Boolean, default=False)

    __table_args__ = (
        Index("idx_rating_user", "algorithm_user_id"),
        Index("idx_rating_movie", "original_movie_id"),
        Index("idx_rating_positive", "is_positive"),
    )


class TrainingMetricRowDB(Base):
    __tablename__ = "training_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), default="lightgcn")
    model_version: Mapped[str] = mapped_column(String(64), default="v1")
    label: Mapped[str] = mapped_column(String(128), nullable=False)
    mode: Mapped[str] = mapped_column(String(64), nullable=False)
    target: Mapped[str] = mapped_column(String(64), nullable=False)
    metrics_json: Mapped[dict] = mapped_column(MySQLJSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)


class RecommendationLogRow(Base):
    __tablename__ = "recommendation_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    request_id: Mapped[str] = mapped_column(String(64), nullable=False)
    passenger_code: Mapped[str | None] = mapped_column(String(64), nullable=True)
    algorithm_user_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    top_k: Mapped[int] = mapped_column(Integer, nullable=False)
    source: Mapped[str] = mapped_column(String(64), nullable=False)
    request_json: Mapped[dict] = mapped_column(MySQLJSON, nullable=False)
    response_json: Mapped[dict] = mapped_column(MySQLJSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)

    __table_args__ = (Index("idx_rec_log_request_id", "request_id"),)


class ModelArtifactRow(Base):
    __tablename__ = "model_artifacts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    model_name: Mapped[str] = mapped_column(String(64), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False)
    artifact_path: Mapped[str] = mapped_column(Text, nullable=False)
    metrics_path: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.utcnow)
