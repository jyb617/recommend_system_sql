from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except Exception:  # noqa: BLE001
    load_dotenv = None


def _load_env_file() -> None:
    if load_dotenv is None:
        return
    backend_root = Path(__file__).resolve().parents[2]
    env_path = backend_root / ".env"
    if env_path.exists():
        load_dotenv(env_path)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or raw == "":
        return default
    return float(raw)


def _env_path(name: str, default: Path, base_dir: Path) -> Path:
    raw = os.getenv(name)
    path = Path(os.path.expandvars(os.path.expanduser(raw))) if raw else default
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


@dataclass(frozen=True)
class Settings:
    backend_root: Path
    demo_root: Path
    repo_root: Path
    backend_data_dir: Path
    movielens_data_dir: Path
    lightgcn_model_path: Path
    lightgcn_metrics_path: Path
    food_dataset_dir: Path
    music_dataset_dir: Path
    food_lightgcn_model_path: Path
    food_lightgcn_metrics_path: Path
    music_lightgcn_model_path: Path
    music_lightgcn_metrics_path: Path
    device: str
    default_top_k: int
    eval_batch_size: int
    holdout_size: int

    # MySQL 改造新增配置
    use_db: bool
    database_url: str


def get_settings() -> Settings:
    _load_env_file()

    backend_root = Path(__file__).resolve().parents[2]
    demo_root = backend_root.parent
    repo_root = demo_root.parent
    backend_data_dir = backend_root / "data"

    movielens_data_dir = _env_path(
        "CABIN_REC_MOVIELENS_DIR",
        repo_root / "data" / "ml-1m",
        backend_root,
    )
    lightgcn_model_path = _env_path(
        "CABIN_REC_LIGHTGCN_MODEL",
        backend_data_dir / "lightgcn_model.pt",
        backend_root,
    )
    lightgcn_metrics_path = _env_path(
        "CABIN_REC_LIGHTGCN_METRICS",
        backend_data_dir / "lightgcn_metrics.json",
        backend_root,
    )
    food_dataset_dir = _env_path(
        "CABIN_REC_FOOD_DATASET_DIR",
        repo_root / "data" / "food-com",
        backend_root,
    )
    music_dataset_dir = _env_path(
        "CABIN_REC_MUSIC_DATASET_DIR",
        repo_root / "data" / "spotify-114k",
        backend_root,
    )
    food_lightgcn_model_path = _env_path(
        "CABIN_REC_FOOD_LIGHTGCN_MODEL",
        backend_data_dir / "food_lightgcn_model.pt",
        backend_root,
    )
    food_lightgcn_metrics_path = _env_path(
        "CABIN_REC_FOOD_LIGHTGCN_METRICS",
        backend_data_dir / "food_lightgcn_metrics.json",
        backend_root,
    )
    music_lightgcn_model_path = _env_path(
        "CABIN_REC_MUSIC_LIGHTGCN_MODEL",
        backend_data_dir / "music_lightgcn_model.pt",
        backend_root,
    )
    music_lightgcn_metrics_path = _env_path(
        "CABIN_REC_MUSIC_LIGHTGCN_METRICS",
        backend_data_dir / "music_lightgcn_metrics.json",
        backend_root,
    )

    return Settings(
        backend_root=backend_root,
        demo_root=demo_root,
        repo_root=repo_root,
        backend_data_dir=backend_data_dir,
        movielens_data_dir=movielens_data_dir,
        lightgcn_model_path=lightgcn_model_path,
        lightgcn_metrics_path=lightgcn_metrics_path,
        food_dataset_dir=food_dataset_dir,
        music_dataset_dir=music_dataset_dir,
        food_lightgcn_model_path=food_lightgcn_model_path,
        food_lightgcn_metrics_path=food_lightgcn_metrics_path,
        music_lightgcn_model_path=music_lightgcn_model_path,
        music_lightgcn_metrics_path=music_lightgcn_metrics_path,
        device=os.getenv("CABIN_REC_DEVICE", "auto"),
        default_top_k=_env_int("CABIN_REC_TOP_K", 10),
        eval_batch_size=_env_int("CABIN_REC_EVAL_BATCH_SIZE", 128),
        holdout_size=_env_int("CABIN_REC_HOLDOUT_SIZE", 5),
        use_db=_env_bool("CABIN_REC_USE_DB", False),
        database_url=os.getenv(
            "CABIN_REC_DB_URL",
            "mysql+pymysql://cabin_rec:cabin_rec_123456@127.0.0.1:3306/cabin_rec?charset=utf8mb4",
        ),
    )
