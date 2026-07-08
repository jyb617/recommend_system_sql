from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class TrainConfig:
    domain: str
    data_dir: Path
    output: Path
    metrics_output: Path
    val_ratio: float
    rating_threshold: float
    embedding_dim: int
    layers: int
    epochs: int
    batch_size: int
    lr: float
    weight_decay: float
    eval_every: int
    eval_batch_size: int
    eval_sample_size: int
    max_users: int
    max_items: int
    max_interactions: int
    min_user_interactions: int
    min_item_interactions: int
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
        outputs = [embeddings]
        for _ in range(self.layers):
            embeddings = torch.sparse.mm(norm_adj, embeddings)
            outputs.append(embeddings)
        final = torch.stack(outputs, dim=0).mean(dim=0)
        return final[: self.num_users], final[self.num_users :]


def parse_args() -> TrainConfig:
    backend_root = Path(__file__).resolve().parents[1]
    script_root = Path(__file__).resolve().parent
    repo_root = backend_root.parents[1] if len(backend_root.parents) > 1 else script_root
    parser = argparse.ArgumentParser(description="Train domain LightGCN with random train/validation split.")
    parser.add_argument("--domain", choices=["movie", "food", "music"], required=True)
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--metrics-output", type=Path, default=None)
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--rating-threshold", type=float, default=4.0)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=32768)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--eval-batch-size", type=int, default=512)
    parser.add_argument("--eval-sample-size", type=int, default=0)
    parser.add_argument("--max-users", type=int, default=0)
    parser.add_argument("--max-items", type=int, default=20000)
    parser.add_argument("--max-interactions", type=int, default=0)
    parser.add_argument("--min-user-interactions", type=int, default=2)
    parser.add_argument("--min-item-interactions", type=int, default=1)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--amp", default="bf16", choices=["bf16", "fp16", "off"])
    parser.add_argument("--topks", default="10,20")
    args = parser.parse_args()

    if args.data_dir is not None:
        default_data = args.data_dir
    elif (script_root / "data").exists():
        default_data = script_root / "data"
    else:
        default_data = {
            "movie": repo_root / "data" / "ml-1m",
            "food": repo_root / "data" / "food-com",
            "music": repo_root / "data" / "msd-taste-profile",
        }[args.domain]
    default_output = backend_root / "data" / (
        "lightgcn_model.pt" if args.domain == "movie" else f"{args.domain}_lightgcn_model.pt"
    )
    default_metrics = backend_root / "data" / (
        "lightgcn_metrics.json" if args.domain == "movie" else f"{args.domain}_lightgcn_metrics.json"
    )
    return TrainConfig(
        domain=args.domain,
        data_dir=args.data_dir or default_data,
        output=args.output or default_output,
        metrics_output=args.metrics_output or default_metrics,
        val_ratio=args.val_ratio,
        rating_threshold=args.rating_threshold,
        embedding_dim=args.embedding_dim,
        layers=args.layers,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        eval_every=args.eval_every,
        eval_batch_size=args.eval_batch_size,
        eval_sample_size=args.eval_sample_size,
        max_users=args.max_users,
        max_items=args.max_items,
        max_interactions=args.max_interactions,
        min_user_interactions=args.min_user_interactions,
        min_item_interactions=args.min_item_interactions,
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


def load_domain(config: TrainConfig) -> dict:
    if config.domain == "movie":
        interactions = load_movie_interactions(config)
    elif config.domain == "food":
        interactions = load_food_interactions(config)
    else:
        interactions = load_music_interactions(config)
    return build_data(interactions, config)


def load_movie_interactions(config: TrainConfig) -> dict[str, list[str]]:
    path = config.data_dir / "ratings.dat"
    if not path.exists():
        raise FileNotFoundError(path)
    by_user: dict[str, list[str]] = defaultdict(list)
    with path.open("r", encoding="latin-1") as file:
        for index, line in enumerate(file):
            if config.max_interactions and index >= config.max_interactions:
                break
            parts = line.strip().split("::")
            if len(parts) != 4 or float(parts[2]) < config.rating_threshold:
                continue
            by_user[parts[0]].append(parts[1])
    return by_user


def load_food_interactions(config: TrainConfig) -> dict[str, list[str]]:
    recipes_path = config.data_dir / "RAW_recipes.csv"
    interactions_path = config.data_dir / "RAW_interactions.csv"
    if not recipes_path.exists() or not interactions_path.exists():
        raise FileNotFoundError("Food.com RAW_recipes.csv or RAW_interactions.csv missing.")
    known_recipes = recipe_ids(recipes_path)
    rows: list[tuple[str, str]] = []
    item_counts: dict[str, int] = defaultdict(int)
    user_counts: dict[str, int] = defaultdict(int)
    with interactions_path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for index, row in enumerate(reader):
            if config.max_interactions and index >= config.max_interactions:
                break
            recipe_id = row.get("recipe_id") or ""
            user_id = row.get("user_id") or ""
            if recipe_id not in known_recipes or not user_id:
                continue
            try:
                rating = float(row.get("rating") or 0)
            except ValueError:
                rating = 0.0
            if rating < config.rating_threshold:
                continue
            rows.append((user_id, recipe_id))
            item_counts[recipe_id] += 1
            user_counts[user_id] += 1

    allowed = {
        item_id
        for item_id, count in item_counts.items()
        if count >= max(config.min_item_interactions, 1)
    }
    if config.max_items and len(allowed) > config.max_items:
        allowed = {item_id for item_id, _ in sorted(item_counts.items(), key=lambda pair: pair[1], reverse=True)[: config.max_items]}

    by_user: dict[str, list[str]] = defaultdict(list)
    for user_id, recipe_id in rows:
        if recipe_id in allowed and user_counts[user_id] >= config.min_user_interactions:
            by_user[f"food-user-{user_id}"].append(f"food-{recipe_id}")
    return by_user


def recipe_ids(path: Path) -> set[str]:
    allowed: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row.get("id"):
                allowed.add(str(row["id"]))
    return allowed


def load_music_interactions(config: TrainConfig) -> dict[str, list[str]]:
    triplets_zip = config.data_dir / "train_triplets.txt.zip"
    if triplets_zip.exists():
        return load_msd_interactions(config, triplets_zip)

    path = config.data_dir / "dataset.csv"
    if not path.exists():
        raise FileNotFoundError(f"Neither MSD train_triplets.txt.zip nor Spotify dataset.csv exists in {config.data_dir}.")
    by_genre: dict[str, list[tuple[str, float]]] = defaultdict(list)
    seen: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if config.max_items and len(seen) >= config.max_items:
                break
            track_id = (row.get("track_id") or "").strip()
            if not track_id or track_id in seen:
                continue
            seen.add(track_id)
            genre = (row.get("track_genre") or "unknown").strip().lower()
            popularity = float(row.get("popularity") or 0)
            by_genre[genre].append((f"spotify-{track_id}", popularity))

    genres = [genre for genre, rows in by_genre.items() if len(rows) >= 20]
    users = config.max_users or min(2000, max(len(genres) * 20, 100))
    by_user: dict[str, list[str]] = {}
    rng = random.Random(config.seed)
    for user_idx in range(users):
        preferred = [genres[user_idx % len(genres)], genres[(user_idx * 7 + 3) % len(genres)]]
        candidates: list[str] = []
        for genre in preferred:
            weighted = sorted(by_genre[genre], key=lambda pair: pair[1], reverse=True)[:300]
            candidates.extend(item_id for item_id, _ in weighted)
        rng.shuffle(candidates)
        by_user[f"spotify-user-{user_idx + 1:05d}"] = list(dict.fromkeys(candidates[:40]))
    return by_user


def load_msd_interactions(config: TrainConfig, triplets_zip: Path) -> dict[str, list[str]]:
    metadata_song_ids = msd_metadata_song_ids(config.data_dir / "unique_tracks.txt")
    rows: list[tuple[str, str, int]] = []
    user_counts: dict[str, int] = defaultdict(int)
    item_counts: dict[str, int] = defaultdict(int)
    with ZipFile(triplets_zip) as archive:
        name = archive.namelist()[0]
        with archive.open(name) as file:
            for index, raw_line in enumerate(file):
                if config.max_interactions and index >= config.max_interactions:
                    break
                parts = raw_line.decode("utf-8").rstrip("\n").split("\t")
                if len(parts) != 3:
                    continue
                user_id, song_id, play_count = parts
                if metadata_song_ids and song_id not in metadata_song_ids:
                    continue
                count = int(play_count)
                if count <= 0:
                    continue
                rows.append((user_id, song_id, count))
                user_counts[user_id] += 1
                item_counts[song_id] += 1

    allowed_items = {
        item_id
        for item_id, count in item_counts.items()
        if count >= max(config.min_item_interactions, 1)
    }
    if config.max_items and len(allowed_items) > config.max_items:
        allowed_items = {item_id for item_id, _ in sorted(item_counts.items(), key=lambda pair: pair[1], reverse=True)[: config.max_items]}

    eligible_users = {
        user_id
        for user_id, count in user_counts.items()
        if count >= max(config.min_user_interactions, 2)
    }
    if config.max_users and len(eligible_users) > config.max_users:
        eligible_users = {user_id for user_id, _ in sorted(user_counts.items(), key=lambda pair: pair[1], reverse=True)[: config.max_users]}

    by_user: dict[str, list[str]] = defaultdict(list)
    for user_id, song_id, count in rows:
        if user_id not in eligible_users or song_id not in allowed_items:
            continue
        by_user[f"msd-user-{user_id}"].extend([f"msd-{song_id}"] * min(count, 5))
    return by_user


def msd_metadata_song_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    song_ids: set[str] = set()
    with path.open("r", encoding="utf-8", errors="replace") as file:
        for line in file:
            parts = line.rstrip("\n").split("<SEP>")
            if len(parts) == 4 and parts[1]:
                song_ids.add(parts[1])
    return song_ids


def build_data(by_user: dict[str, list[str]], config: TrainConfig) -> dict:
    rng = random.Random(config.seed)
    raw_user_ids: list[str] = []
    raw_item_set: set[str] = set()
    user_train_raw: dict[str, list[str]] = {}
    user_targets_raw: dict[str, list[str]] = {}

    for user_id, items in by_user.items():
        unique = list(dict.fromkeys(items))
        if len(unique) < 2:
            continue
        rng.shuffle(unique)
        target_count = max(1, min(len(unique) - 1, round(len(unique) * config.val_ratio)))
        targets = unique[:target_count]
        train = unique[target_count:]
        if not train or not targets:
            continue
        raw_user_ids.append(user_id)
        user_train_raw[user_id] = train
        user_targets_raw[user_id] = targets
        raw_item_set.update(train)
        raw_item_set.update(targets)
        if config.max_users and len(raw_user_ids) >= config.max_users:
            break

    raw_item_ids = sorted(raw_item_set, key=natural_key)
    user_id_to_index = {uid: idx for idx, uid in enumerate(raw_user_ids)}
    item_id_to_index = {item_id: idx for idx, item_id in enumerate(raw_item_ids)}
    user_train_idx: dict[int, list[int]] = {}
    user_targets_idx: dict[int, list[int]] = {}
    train_pairs: list[tuple[int, int]] = []
    for raw_user_id in raw_user_ids:
        user_idx = user_id_to_index[raw_user_id]
        train_idx = [item_id_to_index[item_id] for item_id in user_train_raw[raw_user_id]]
        targets_idx = [item_id_to_index[item_id] for item_id in user_targets_raw[raw_user_id]]
        user_train_idx[user_idx] = train_idx
        user_targets_idx[user_idx] = targets_idx
        train_pairs.extend((user_idx, item_idx) for item_idx in train_idx)

    return {
        "raw_user_ids": raw_user_ids,
        "raw_item_ids": raw_item_ids,
        "raw_movie_ids": [int(item_id) for item_id in raw_item_ids] if config.domain == "movie" else [],
        "user_train_idx": user_train_idx,
        "user_targets_idx": user_targets_idx,
        "user_train_raw": user_train_raw,
        "user_targets_raw": user_targets_raw,
        "train_pairs": np.asarray(train_pairs, dtype=np.int64),
    }


def natural_key(value: str) -> tuple[int, str]:
    digits = "".join(ch for ch in value if ch.isdigit())
    return (int(digits) if digits else 0, value)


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
    return torch.sparse_coo_tensor(torch.stack([rows, cols], dim=0), values, (node_count, node_count)).coalesce().to(device)


def sample_batch(rng: np.random.Generator, train_pairs: np.ndarray, train_item_sets: list[set[int]], num_items: int, batch_size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    pair_indices = rng.integers(0, len(train_pairs), size=batch_size)
    batch = train_pairs[pair_indices]
    users = batch[:, 0].copy()
    positives = batch[:, 1].copy()
    negatives = rng.integers(0, num_items, size=batch_size, dtype=np.int64)
    for idx, user_idx in enumerate(users):
        while int(negatives[idx]) in train_item_sets[int(user_idx)]:
            negatives[idx] = rng.integers(0, num_items)
    return users, positives, negatives


def bpr_loss(model: LightGCN, user_emb: torch.Tensor, item_emb: torch.Tensor, users: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor, weight_decay: float) -> torch.Tensor:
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


@torch.no_grad()
def evaluate(model: LightGCN, norm_adj: torch.Tensor, data: dict, device: torch.device, topks: list[int], eval_batch_size: int, eval_sample_size: int) -> tuple[list[dict], torch.Tensor, torch.Tensor]:
    model.eval()
    user_emb, item_emb = model.propagate(norm_adj)
    user_ids = list(data["user_targets_idx"])
    if eval_sample_size > 0 and eval_sample_size < len(user_ids):
        user_ids = random.sample(user_ids, k=eval_sample_size)
    max_k = max(topks)
    totals = {k: {"hit_users": 0, "hit_items": 0, "recommended": 0, "targets": 0} for k in topks}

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
            for k in topks:
                recs = top_items[:k]
                hit_count = sum(1 for item_idx in recs if item_idx in targets)
                totals[k]["hit_users"] += 1 if hit_count else 0
                totals[k]["hit_items"] += hit_count
                totals[k]["recommended"] += len(recs)
                totals[k]["targets"] += len(targets)

    metrics = {"EvaluatedUsers": float(len(user_ids))}
    for k in topks:
        hit_items = totals[k]["hit_items"]
        recommended = max(totals[k]["recommended"], 1)
        targets = max(totals[k]["targets"], 1)
        users = max(len(user_ids), 1)
        precision = hit_items / recommended
        metrics[f"Hit@{k}"] = round(totals[k]["hit_users"] / users, 6)
        metrics[f"Accuracy@{k}"] = round(precision, 6)
        metrics[f"Precision@{k}"] = round(precision, 6)
        metrics[f"Recall@{k}"] = round(hit_items / targets, 6)
    rows = [{"label": "Random Split Precision@N", "mode": "lightgcn", "target": "random_validation", "metrics": metrics}]
    return rows, user_emb.detach().cpu(), item_emb.detach().cpu()


def save_artifacts(config: TrainConfig, data: dict, metrics_rows: list[dict], user_emb: torch.Tensor, item_emb: torch.Tensor, elapsed: float) -> None:
    raw_user_ids = [int(uid) for uid in data["raw_user_ids"]] if config.domain == "movie" else data["raw_user_ids"]
    user_train = data["user_train_raw"]
    user_targets = data["user_targets_raw"]
    if config.domain == "movie":
        user_train = {str(uid): [int(item_id) for item_id in items] for uid, items in user_train.items()}
        user_targets = {str(uid): [int(item_id) for item_id in items] for uid, items in user_targets.items()}
    payload = {
        "metadata": {
            **asdict(config),
            "data_dir": str(config.data_dir),
            "output": str(config.output),
            "metrics_output": str(config.metrics_output),
            "algorithm": "lightgcn",
            "split": "random",
            "accuracy_definition": "Precision@N = hit_items / recommended_items",
            "elapsed_seconds": round(elapsed, 3),
            "num_users": len(data["raw_user_ids"]),
            "num_items": len(data["raw_item_ids"]),
        },
        "raw_user_ids": raw_user_ids,
        "raw_item_ids": data["raw_item_ids"],
        "raw_movie_ids": data["raw_movie_ids"],
        "user_train": user_train,
        "user_targets": user_targets,
        "user_embedding": user_emb,
        "item_embedding": item_emb,
        "metrics_rows": metrics_rows,
    }
    config.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, config.output)
    config.metrics_output.parent.mkdir(parents=True, exist_ok=True)
    config.metrics_output.write_text(
        json.dumps({"algorithm": "lightgcn", "domain": config.domain, "split": "random", "rows": metrics_rows}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def main() -> None:
    config = parse_args()
    set_seed(config.seed)
    device = resolve_device(config.device)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    data = load_domain(config)
    num_users = len(data["raw_user_ids"])
    num_items = len(data["raw_item_ids"])
    if num_users == 0 or num_items == 0 or len(data["train_pairs"]) == 0:
        raise RuntimeError("No trainable interactions after filtering.")
    train_item_sets = [set(data["user_train_idx"].get(uid, [])) for uid in range(num_users)]
    norm_adj = build_norm_adj(num_users, num_items, data["user_train_idx"], device)
    model = LightGCN(num_users, num_items, config.embedding_dim, config.layers).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr, weight_decay=0.0)
    rng = np.random.default_rng(config.seed)
    amp_enabled = device.type == "cuda" and config.amp != "off"
    amp_dtype = torch.bfloat16 if config.amp == "bf16" else torch.float16
    steps_per_epoch = max(math.ceil(len(data["train_pairs"]) / config.batch_size), 1)
    print(f"domain={config.domain} device={device} users={num_users} items={num_items} train_pairs={len(data['train_pairs'])}")

    started = time.time()
    latest_rows: list[dict] = []
    final_user_emb: torch.Tensor | None = None
    final_item_emb: torch.Tensor | None = None
    for epoch in range(1, config.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for _ in range(steps_per_epoch):
            users_np, pos_np, neg_np = sample_batch(rng, data["train_pairs"], train_item_sets, num_items, config.batch_size)
            users = torch.as_tensor(users_np, dtype=torch.long, device=device)
            positives = torch.as_tensor(pos_np, dtype=torch.long, device=device)
            negatives = torch.as_tensor(neg_np, dtype=torch.long, device=device)
            optimizer.zero_grad(set_to_none=True)
            user_emb, item_emb = model.propagate(norm_adj)
            with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=amp_enabled):
                loss = bpr_loss(model, user_emb, item_emb, users, positives, negatives, config.weight_decay)
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.detach().cpu())
        if epoch == 1 or epoch == config.epochs or epoch % config.eval_every == 0:
            latest_rows, final_user_emb, final_item_emb = evaluate(model, norm_adj, data, device, config.topks, config.eval_batch_size, config.eval_sample_size)
            print(f"epoch={epoch} loss={epoch_loss / steps_per_epoch:.5f} metrics={latest_rows[0]['metrics']}")
        else:
            print(f"epoch={epoch} loss={epoch_loss / steps_per_epoch:.5f}")

    if final_user_emb is None or final_item_emb is None:
        latest_rows, final_user_emb, final_item_emb = evaluate(model, norm_adj, data, device, config.topks, config.eval_batch_size, config.eval_sample_size)
    elapsed = time.time() - started
    save_artifacts(config, data, latest_rows, final_user_emb, final_item_emb, elapsed)
    print(f"saved model: {config.output}")
    print(f"saved metrics: {config.metrics_output}")


if __name__ == "__main__":
    main()
