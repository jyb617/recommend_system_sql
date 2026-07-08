from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TrainConfig:
    data_dir: Path
    output: Path
    metrics_output: Path
    rating_threshold: float
    holdout_size: int
    embedding_dim: int
    layers: int
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    eval_every: int
    eval_batch_size: int
    eval_sample_size: int
    max_train_samples: int
    seed: int
    device: str
    amp: str
    topks: list[int]


class LightGCN(nn.Module):
    def __init__(self, num_users: int, num_items: int, embedding_dim: int, layers: int):
        super().__init__()
        self.num_users = num_users
        self.num_items = num_items
        self.layers = layers
        self.user_embedding = nn.Embedding(num_users, embedding_dim)
        self.item_embedding = nn.Embedding(num_items, embedding_dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)

    def propagate(self, norm_adj: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        embeddings = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        layer_outputs = [embeddings]
        for _ in range(self.layers):
            embeddings = torch.sparse.mm(norm_adj, embeddings)
            layer_outputs.append(embeddings)
        final = torch.stack(layer_outputs, dim=0).mean(dim=0)
        return final[: self.num_users], final[self.num_users :]


def parse_args() -> TrainConfig:
    backend_root = Path(__file__).resolve().parents[1]
    demo_root = backend_root.parent
    repo_root = demo_root.parent
    parser = argparse.ArgumentParser(
        description="Train LightGCN on MovieLens 1M for cabin-rec-demo."
    )
    parser.add_argument("--data-dir", type=Path, default=repo_root / "data" / "ml-1m")
    parser.add_argument("--output", type=Path, default=backend_root / "data" / "lightgcn_model.pt")
    parser.add_argument("--metrics-output", type=Path, default=backend_root / "data" / "lightgcn_metrics.json")
    parser.add_argument("--rating-threshold", type=float, default=4.0)
    parser.add_argument("--holdout-size", type=int, default=5)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-batch-size", type=int, default=1024)
    parser.add_argument("--eval-sample-size", type=int, default=0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    parser.add_argument("--topks", default="10,20")
    args = parser.parse_args()
    return TrainConfig(
        data_dir=args.data_dir,
        output=args.output,
        metrics_output=args.metrics_output,
        rating_threshold=args.rating_threshold,
        holdout_size=args.holdout_size,
        embedding_dim=args.embedding_dim,
        layers=args.layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eval_every=args.eval_every,
        eval_batch_size=args.eval_batch_size,
        eval_sample_size=args.eval_sample_size,
        max_train_samples=args.max_train_samples,
        seed=args.seed,
        device=args.device,
        amp=args.amp,
        topks=[int(item.strip()) for item in args.topks.split(",") if item.strip()],
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device: str) -> torch.device:
    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but torch.cuda.is_available() is false.")
        return torch.device("cuda")
    if device == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_movielens(config: TrainConfig) -> dict:
    ratings_path = config.data_dir / "ratings.dat"
    if not ratings_path.exists():
        raise FileNotFoundError(f"ratings.dat not found: {ratings_path}")

    by_user: dict[int, list[tuple[int, int]]] = defaultdict(list)
    with ratings_path.open("r", encoding="latin-1") as f:
        for line in f:
            parts = line.strip().split("::")
            if len(parts) != 4:
                continue
            user_id = int(parts[0])
            movie_id = int(parts[1])
            rating = float(parts[2])
            timestamp = int(parts[3])
            if rating >= config.rating_threshold:
                by_user[user_id].append((movie_id, timestamp))

    raw_user_ids = sorted(uid for uid, rows in by_user.items() if len(rows) > config.holdout_size)
    raw_movie_ids = sorted({movie_id for uid in raw_user_ids for movie_id, _ in by_user[uid]})
    user_id_to_index = {uid: idx for idx, uid in enumerate(raw_user_ids)}
    movie_id_to_index = {mid: idx for idx, mid in enumerate(raw_movie_ids)}

    user_train_idx: dict[int, list[int]] = {}
    user_targets_idx: dict[int, list[int]] = {}
    user_train_raw: dict[int, list[int]] = {}
    user_targets_raw: dict[int, list[int]] = {}
    train_pairs: list[tuple[int, int]] = []

    for raw_user_id in raw_user_ids:
        rows = sorted(by_user[raw_user_id], key=lambda row: row[1])
        sequence = [movie_id for movie_id, _ in rows]
        train_raw = sequence[: -config.holdout_size]
        targets_raw = sequence[-config.holdout_size :]
        user_index = user_id_to_index[raw_user_id]
        train_idx = [movie_id_to_index[mid] for mid in train_raw]
        targets_idx = [movie_id_to_index[mid] for mid in targets_raw]
        user_train_idx[user_index] = train_idx
        user_targets_idx[user_index] = targets_idx
        user_train_raw[raw_user_id] = train_raw
        user_targets_raw[raw_user_id] = targets_raw
        train_pairs.extend((user_index, item_index) for item_index in train_idx)

    return {
        "raw_user_ids": raw_user_ids,
        "raw_movie_ids": raw_movie_ids,
        "user_train_idx": user_train_idx,
        "user_targets_idx": user_targets_idx,
        "user_train_raw": user_train_raw,
        "user_targets_raw": user_targets_raw,
        "train_pairs": np.asarray(train_pairs, dtype=np.int64),
    }


def build_norm_adj(num_users: int, num_items: int, user_train_idx: dict[int, list[int]], device: torch.device) -> torch.Tensor:
    row: list[int] = []
    col: list[int] = []
    for user_idx, items in user_train_idx.items():
        item_nodes = [num_users + item_idx for item_idx in items]
        row.extend([user_idx] * len(item_nodes))
        col.extend(item_nodes)
        row.extend(item_nodes)
        col.extend([user_idx] * len(item_nodes))

    rows = torch.tensor(row, dtype=torch.long)
    cols = torch.tensor(col, dtype=torch.long)
    node_count = num_users + num_items
    degree = torch.bincount(rows, minlength=node_count).float()
    values = degree[rows].pow(-0.5) * degree[cols].pow(-0.5)
    values[torch.isinf(values)] = 0.0
    indices = torch.stack([rows, cols], dim=0)
    return torch.sparse_coo_tensor(indices, values, (node_count, node_count)).coalesce().to(device)


def sample_batch(
    rng: np.random.Generator,
    train_pairs: np.ndarray,
    train_item_sets: list[set[int]],
    num_items: int,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pair_indices = rng.integers(0, len(train_pairs), size=batch_size)
    batch = train_pairs[pair_indices]
    users = batch[:, 0].copy()
    positives = batch[:, 1].copy()
    negatives = rng.integers(0, num_items, size=batch_size, dtype=np.int64)
    for idx, user_idx in enumerate(users):
        while int(negatives[idx]) in train_item_sets[int(user_idx)]:
            negatives[idx] = rng.integers(0, num_items)
    return users, positives, negatives


def bpr_loss(
    model: LightGCN,
    user_emb: torch.Tensor,
    item_emb: torch.Tensor,
    users: torch.Tensor,
    positives: torch.Tensor,
    negatives: torch.Tensor,
    weight_decay: float,
) -> torch.Tensor:
    u = user_emb[users]
    pos = item_emb[positives]
    neg = item_emb[negatives]
    pos_scores = (u * pos).sum(dim=1)
    neg_scores = (u * neg).sum(dim=1)
    loss = -F.logsigmoid(pos_scores - neg_scores).mean()
    reg = (
        model.user_embedding(users).norm(2).pow(2)
        + model.item_embedding(positives).norm(2).pow(2)
        + model.item_embedding(negatives).norm(2).pow(2)
    ) / max(users.numel(), 1)
    return loss + weight_decay * reg


def ndcg_from_ranks(ranks: list[int], top_k: int, target_count: int) -> float:
    hits = [rank for rank in ranks if rank <= top_k]
    ideal_count = min(target_count, top_k)
    ideal_dcg = sum(1.0 / math.log2(idx + 2) for idx in range(ideal_count))
    if ideal_dcg == 0:
        return 0.0
    dcg = sum(1.0 / math.log2(rank + 1) for rank in hits)
    return dcg / ideal_dcg


@torch.no_grad()
def evaluate(
    model: LightGCN,
    norm_adj: torch.Tensor,
    data: dict,
    device: torch.device,
    topks: list[int],
    eval_batch_size: int,
    eval_sample_size: int,
) -> tuple[list[dict], torch.Tensor, torch.Tensor]:
    model.eval()
    user_emb, item_emb = model.propagate(norm_adj)
    user_ids = list(data["user_targets_idx"])
    if eval_sample_size > 0 and eval_sample_size < len(user_ids):
        user_ids = random.sample(user_ids, k=eval_sample_size)

    max_k = max(topks)
    totals = {
        k: {"hit": 0.0, "precision": 0.0, "recall": 0.0, "ndcg": 0.0}
        for k in topks
    }
    evaluated = 0

    for start in range(0, len(user_ids), eval_batch_size):
        batch_users = user_ids[start : start + eval_batch_size]
        scores = user_emb[batch_users] @ item_emb.T
        for row_idx, user_idx in enumerate(batch_users):
            train_items = data["user_train_idx"][user_idx]
            if train_items:
                scores[row_idx, torch.tensor(train_items, device=device)] = -torch.inf

        top_indices = torch.topk(scores, k=min(max_k, item_emb.shape[0]), dim=1).indices.cpu().tolist()
        for user_idx, top_items in zip(batch_users, top_indices, strict=True):
            targets = set(data["user_targets_idx"][user_idx])
            target_count = len(targets)
            if target_count == 0:
                continue
            evaluated += 1
            rank_by_item = {item_idx: rank for rank, item_idx in enumerate(top_items, start=1)}
            ranks = [rank_by_item[item_idx] for item_idx in targets if item_idx in rank_by_item]
            for k in topks:
                hit_count = sum(1 for rank in ranks if rank <= k)
                totals[k]["hit"] += 1.0 if hit_count > 0 else 0.0
                totals[k]["precision"] += hit_count / k
                totals[k]["recall"] += hit_count / target_count
                totals[k]["ndcg"] += ndcg_from_ranks(ranks, k, target_count)

    rows: list[dict] = []
    denom = max(evaluated, 1)
    metrics = {"EvaluatedUsers": float(evaluated)}
    for k in topks:
        metrics[f"Hit@{k}"] = round(totals[k]["hit"] / denom, 6)
        metrics[f"Accuracy@{k}"] = round(totals[k]["hit"] / denom, 6)
        metrics[f"Precision@{k}"] = round(totals[k]["precision"] / denom, 6)
        metrics[f"Recall@{k}"] = round(totals[k]["recall"] / denom, 6)
        metrics[f"NDCG@{k}"] = round(totals[k]["ndcg"] / denom, 6)
    rows.append({"label": "Holdout Last-N", "mode": "lightgcn", "target": "holdout", "metrics": metrics})
    return rows, user_emb.detach().cpu(), item_emb.detach().cpu()


def save_artifacts(
    config: TrainConfig,
    data: dict,
    metrics_rows: list[dict],
    user_emb: torch.Tensor,
    item_emb: torch.Tensor,
    elapsed_seconds: float,
) -> None:
    payload = {
        "metadata": {
            **asdict(config),
            "data_dir": str(config.data_dir),
            "output": str(config.output),
            "metrics_output": str(config.metrics_output),
            "algorithm": "lightgcn",
            "elapsed_seconds": round(elapsed_seconds, 3),
            "num_users": len(data["raw_user_ids"]),
            "num_items": len(data["raw_movie_ids"]),
        },
        "raw_user_ids": data["raw_user_ids"],
        "raw_movie_ids": data["raw_movie_ids"],
        "user_train": {str(k): v for k, v in data["user_train_raw"].items()},
        "user_targets": {str(k): v for k, v in data["user_targets_raw"].items()},
        "user_embedding": user_emb,
        "item_embedding": item_emb,
        "metrics_rows": metrics_rows,
    }
    config.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, config.output)

    metrics_payload = {
        "algorithm": "lightgcn",
        "holdout_size": config.holdout_size,
        "rows": metrics_rows,
    }
    config.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    config.metrics_output.write_text(
        json.dumps(metrics_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    config = parse_args()
    set_seed(config.seed)
    device = resolve_device(config.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    data = load_movielens(config)
    num_users = len(data["raw_user_ids"])
    num_items = len(data["raw_movie_ids"])
    train_pairs = data["train_pairs"]
    if config.max_train_samples > 0:
        train_pairs = train_pairs[: config.max_train_samples]

    train_item_sets = [set(data["user_train_idx"].get(uid, [])) for uid in range(num_users)]
    norm_adj = build_norm_adj(num_users, num_items, data["user_train_idx"], device)
    model = LightGCN(num_users, num_items, config.embedding_dim, config.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.0)
    rng = np.random.default_rng(config.seed)
    amp_enabled = device.type == "cuda" and config.amp != "off"
    amp_dtype = torch.bfloat16 if config.amp == "bf16" else torch.float16
    steps_per_epoch = max(math.ceil(len(train_pairs) / config.batch_size), 1)

    print(f"device={device} cuda={torch.cuda.get_device_name(0) if device.type == 'cuda' else '-'}")
    print(f"users={num_users} items={num_items} train_pairs={len(train_pairs)}")
    print(f"epochs={config.epochs} batch_size={config.batch_size} steps_per_epoch={steps_per_epoch}")

    started = time.time()
    latest_rows: list[dict] = []
    final_user_emb: torch.Tensor | None = None
    final_item_emb: torch.Tensor | None = None

    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for _ in range(steps_per_epoch):
            users_np, pos_np, neg_np = sample_batch(
                rng,
                train_pairs,
                train_item_sets,
                num_items,
                config.batch_size,
            )
            users = torch.as_tensor(users_np, dtype=torch.long, device=device)
            positives = torch.as_tensor(pos_np, dtype=torch.long, device=device)
            negatives = torch.as_tensor(neg_np, dtype=torch.long, device=device)

            optimizer.zero_grad(set_to_none=True)
            user_emb, item_emb = model.propagate(norm_adj)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss = bpr_loss(
                    model,
                    user_emb,
                    item_emb,
                    users,
                    positives,
                    negatives,
                    config.weight_decay,
                )
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())

        should_eval = epoch == 1 or epoch == config.epochs or epoch % config.eval_every == 0
        if should_eval:
            latest_rows, final_user_emb, final_item_emb = evaluate(
                model,
                norm_adj,
                data,
                device,
                config.topks,
                config.eval_batch_size,
                config.eval_sample_size,
            )
            metric_text = " ".join(
                f"{key}={value}"
                for key, value in latest_rows[0]["metrics"].items()
                if key != "EvaluatedUsers"
            )
            print(f"epoch={epoch} loss={epoch_loss / steps_per_epoch:.5f} {metric_text}")
        else:
            print(f"epoch={epoch} loss={epoch_loss / steps_per_epoch:.5f}")

    if final_user_emb is None or final_item_emb is None:
        latest_rows, final_user_emb, final_item_emb = evaluate(
            model,
            norm_adj,
            data,
            device,
            config.topks,
            config.eval_batch_size,
            config.eval_sample_size,
        )

    elapsed = time.time() - started
    save_artifacts(config, data, latest_rows, final_user_emb, final_item_emb, elapsed)
    print(f"saved model: {config.output}")
    print(f"saved metrics: {config.metrics_output}")
    print(f"elapsed_seconds={elapsed:.1f}")


if __name__ == "__main__":
    main()
