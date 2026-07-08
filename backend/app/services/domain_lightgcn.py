from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


@dataclass
class DomainLightGCNState:
    ready: bool = False
    reasons: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    user_embedding: torch.Tensor | None = None
    item_embedding: torch.Tensor | None = None
    raw_user_ids: list[str] = field(default_factory=list)
    raw_item_ids: list[str] = field(default_factory=list)
    user_id_to_index: dict[str, int] = field(default_factory=dict)
    item_id_to_index: dict[str, int] = field(default_factory=dict)
    user_train: dict[str, list[str]] = field(default_factory=dict)
    user_targets: dict[str, list[str]] = field(default_factory=dict)
    metrics_rows: list[dict] = field(default_factory=list)


class DomainLightGCNModel:
    def __init__(self, model_path: Path):
        self.model_path = model_path
        self.state = DomainLightGCNState()
        self.reload()

    def reload(self) -> None:
        self.state = DomainLightGCNState()
        if not self.model_path.exists():
            self.state.reasons = [f"missing_model:{self.model_path}"]
            return
        try:
            try:
                payload = torch.load(self.model_path, map_location="cpu", weights_only=False)
            except TypeError:
                payload = torch.load(self.model_path, map_location="cpu")
            self._load_payload(payload)
        except Exception as exc:  # noqa: BLE001
            self.state = DomainLightGCNState(reasons=[f"model_load_failed:{exc}"])

    def is_available(self) -> bool:
        return self.state.ready and self.state.user_embedding is not None and self.state.item_embedding is not None

    def recommend(self, user_id: str, top_k: int, exclude_items: set[str] | None = None) -> list[tuple[str, float, float]]:
        if not self.is_available() or self.state.user_embedding is None or self.state.item_embedding is None:
            return []
        user_index = self.state.user_id_to_index.get(str(user_id))
        if user_index is None:
            return []
        scores = torch.mv(self.state.item_embedding, self.state.user_embedding[user_index].float())
        for item_id in exclude_items or set():
            item_index = self.state.item_id_to_index.get(str(item_id))
            if item_index is not None:
                scores[item_index] = -torch.inf
        k = min(max(top_k, 1), scores.numel())
        values, indices = torch.topk(scores, k=k)
        raw = [
            (self.state.raw_item_ids[int(idx)], float(score))
            for score, idx in zip(values.tolist(), indices.tolist(), strict=True)
            if math.isfinite(float(score))
        ]
        return self._with_confidence(raw)

    def rank_all(self, user_id: str, exclude_items: set[str] | None = None) -> list[tuple[str, float, float]]:
        return self.recommend(user_id, len(self.state.raw_item_ids), exclude_items=exclude_items)

    def _load_payload(self, payload: dict[str, Any]) -> None:
        raw_user_ids = [str(uid) for uid in payload["raw_user_ids"]]
        raw_item_ids = [str(item_id) for item_id in payload["raw_item_ids"]]
        user_train = {
            str(uid): [str(item_id) for item_id in items]
            for uid, items in payload.get("user_train", {}).items()
        }
        user_targets = {
            str(uid): [str(item_id) for item_id in items]
            for uid, items in payload.get("user_targets", {}).items()
        }
        self.state = DomainLightGCNState(
            ready=True,
            reasons=[],
            metadata=dict(payload.get("metadata", {})),
            user_embedding=payload["user_embedding"].detach().cpu().float(),
            item_embedding=payload["item_embedding"].detach().cpu().float(),
            raw_user_ids=raw_user_ids,
            raw_item_ids=raw_item_ids,
            user_id_to_index={uid: index for index, uid in enumerate(raw_user_ids)},
            item_id_to_index={item_id: index for index, item_id in enumerate(raw_item_ids)},
            user_train=user_train,
            user_targets=user_targets,
            metrics_rows=list(payload.get("metrics_rows", [])),
        )

    @staticmethod
    def _with_confidence(scored: list[tuple[str, float]]) -> list[tuple[str, float, float]]:
        if not scored:
            return []
        scores = [score for _, score in scored]
        min_score = min(scores)
        max_score = max(scores)
        span = max_score - min_score
        result: list[tuple[str, float, float]] = []
        for item_id, score in scored:
            normalized = 0.5 if span == 0 else (score - min_score) / span
            confidence = round(max(0.45, min(0.96, 0.5 + normalized * 0.46)), 4)
            result.append((item_id, score, confidence))
        return result
