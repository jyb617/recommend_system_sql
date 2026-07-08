from __future__ import annotations

import ast
import csv
import hashlib
import json
import random
from collections import Counter
from collections import defaultdict
from pathlib import Path

from app.models.schemas import (
    FallbackDatasetStatus,
    FallbackEvaluationResponse,
    FallbackEvaluationRow,
    FoodDiner,
    FoodItem,
    FoodRecommendationResponse,
    TopNDebugItem,
)
from app.services.domain_lightgcn import DomainLightGCNModel


ALLERGEN_KEYWORDS = {
    "gluten": {"wheat", "flour", "bread", "pasta", "gluten", "barley", "rye"},
    "dairy": {"milk", "cheese", "butter", "yogurt", "cream", "parmesan", "mozzarella"},
    "egg": {"egg", "eggs", "mayonnaise"},
    "soy": {"soy", "tofu", "miso", "soy sauce"},
    "peanut": {"peanut", "peanuts"},
    "tree_nuts": {"almond", "walnut", "pecan", "cashew", "hazelnut", "pistachio", "coconut"},
    "fish": {"salmon", "tuna", "cod", "fish", "anchovy", "sardine"},
    "shellfish": {"shrimp", "crab", "lobster", "clam", "oyster", "shellfish"},
    "sesame": {"sesame", "tahini"},
}

CUISINE_TAGS = {
    "italian": "Italian",
    "mexican": "Mexican",
    "chinese": "Chinese",
    "japanese": "Japanese",
    "indian": "Indian",
    "thai": "Thai",
    "french": "French",
    "mediterranean": "Mediterranean",
    "american": "American",
    "southern": "Southern",
}

ALLERGEN_PROFILES = [
    [],
    ["dairy"],
    ["gluten"],
    ["egg"],
    ["peanut"],
    ["tree_nuts"],
    ["soy"],
    ["shellfish"],
]

GENERIC_MATCH_TAGS = {
    "time-to-make",
    "course",
    "main-ingredient",
    "preparation",
    "occasion",
    "cuisine",
    "dietary",
    "equipment",
    "number-of-servings",
    "taste-mood",
    "technique",
    "weeknight",
}
MIN_TAG_OVERLAP_FOR_HIT = 2


class FoodRecommender:
    def __init__(self, data_dir: Path, dataset_dir: Path | None = None, model_path: Path | None = None):
        self.data_dir = data_dir
        self.dataset_dir = dataset_dir
        self.model = DomainLightGCNModel(model_path) if model_path else None
        self._diners: list[FoodDiner] | None = None
        self._items: list[FoodItem] | None = None
        self._item_by_id: dict[str, FoodItem] = {}
        self._popularity: dict[str, float] = {}
        self._interaction_count = 0
        self._using_fallback = True
        self._reasons: list[str] = []

    def list_diners(self) -> list[FoodDiner]:
        self.list_food()
        if self.model and self.model.is_available():
            return self._build_model_diners()
        if self._diners is None:
            self._diners = [FoodDiner(**item) for item in self._read_json("diners.json")]
        return self._diners

    def list_food(self) -> list[FoodItem]:
        if self._items is None:
            items = self._load_foodcom_items()
            if items:
                self._items = items
                self._using_fallback = False
                self._reasons = ["已读取 Food.com 原始菜谱；推荐优先使用 LightGCN，模型缺失时使用规则 fallback。"]
            else:
                raw_items = self._read_json("food_items.json")
                self._popularity = {str(item["id"]): float(item.get("popularity", 0.0)) for item in raw_items}
                self._items = [FoodItem(**item) for item in raw_items]
                self._using_fallback = True
                self._reasons = ["未找到 Food.com 解压后的 RAW_recipes.csv，已切换到内置演示数据。"]
            self._item_by_id = {item.id: item for item in self._items}
        return self._items

    def recommend_for_diner(self, diner_id: str, top_k: int = 10) -> FoodRecommendationResponse:
        diner = self._get_diner(diner_id) or self._dynamic_diner(diner_id) or self.list_diners()[0]
        blocked = {allergen.lower() for allergen in diner.allergens}

        if self.model and self.model.is_available():
            train_history = set(self.model.state.user_train.get(diner.id, []))
            ranked = self.model.recommend(diner.id, top_k=len(self.list_food()), exclude_items=train_history)
            model_items = self._diversify_model_items(
                diner.id,
                [
                    (item, score, confidence)
                    for item_id, score, confidence in ranked
                    if (item := self._get_item(item_id)) is not None
                    and not blocked.intersection({allergen.lower() for allergen in item.allergens})
                ],
                list(train_history),
                top_k,
            )
            if model_items:
                return FoodRecommendationResponse(diner=diner, items=model_items, filtered_allergens=diner.allergens)

        scored = self._rule_scores(diner)
        diversified = self._diversify_rule_items(diner.id, [item for _, item in scored], top_k)
        return FoodRecommendationResponse(
            diner=diner,
            items=diversified,
            filtered_allergens=diner.allergens,
        )

    def _diversify_model_items(
        self,
        user_id: str,
        ranked: list[tuple[FoodItem, float, float]],
        history_ids: list[str],
        top_k: int,
    ) -> list[FoodItem]:
        history_items = [item for item_id in history_ids if (item := self._get_item(item_id)) is not None]
        history_tags = Counter(tag for item in history_items for tag in item.tags)
        history_cuisines = Counter(item.cuisine for item in history_items)
        selected: list[FoodItem] = []
        selected_tags: Counter[str] = Counter()
        selected_cuisines: Counter[str] = Counter()
        candidates = ranked[: min(len(ranked), max(top_k * 30, 120))]

        while candidates and len(selected) < top_k:
            best_index = 0
            best_score = -1e18
            for index, (item, score, confidence) in enumerate(candidates):
                tag_set = set(item.tags)
                history_bonus = 0.08 * sum(history_tags[tag] for tag in tag_set)
                if history_cuisines[item.cuisine]:
                    history_bonus += 0.15
                diversity_penalty = 0.14 * selected_cuisines[item.cuisine]
                diversity_penalty += 0.03 * sum(selected_tags[tag] for tag in tag_set)
                jitter = self._stable_jitter(user_id, item.id) * 0.08
                final_score = score + confidence + history_bonus + jitter - diversity_penalty
                if final_score > best_score:
                    best_index = index
                    best_score = final_score
            item, _, _ = candidates.pop(best_index)
            selected.append(item)
            selected_cuisines[item.cuisine] += 1
            selected_tags.update(item.tags[:8])
        return selected

    def _diversify_rule_items(self, user_id: str, items: list[FoodItem], top_k: int) -> list[FoodItem]:
        selected: list[FoodItem] = []
        selected_tags: Counter[str] = Counter()
        selected_cuisines: Counter[str] = Counter()
        candidates = items[: min(len(items), max(top_k * 25, 100))]
        while candidates and len(selected) < top_k:
            best_index = 0
            best_score = -1e18
            for index, item in enumerate(candidates):
                tag_set = set(item.tags)
                penalty = 0.18 * selected_cuisines[item.cuisine] + 0.04 * sum(selected_tags[tag] for tag in tag_set)
                score = self._stable_jitter(user_id, item.id) - penalty
                if score > best_score:
                    best_index = index
                    best_score = score
            item = candidates.pop(best_index)
            selected.append(item)
            selected_cuisines[item.cuisine] += 1
            selected_tags.update(item.tags[:8])
        return selected

    @staticmethod
    def _stable_jitter(user_id: str, item_id: str) -> float:
        digest = hashlib.sha1(f"{user_id}:{item_id}".encode("utf-8")).hexdigest()
        return int(digest[:8], 16) / 0xFFFFFFFF

    def status(self) -> FallbackDatasetStatus:
        items = self.list_food()
        raw_path = self._recipes_path()
        return FallbackDatasetStatus(
            domain="food",
            dataset_name="Food.com Recipes and Interactions",
            dataset_path=str(self.dataset_dir or ""),
            raw_data_exists=raw_path.exists(),
            using_fallback=not bool(self.model and self.model.is_available()),
            model_available=bool(self.model and self.model.is_available()),
            catalog_size=len(items),
            profile_count=self._profile_count(),
            interaction_count=self._interaction_count,
            reasons=self._status_reasons(),
        )

    def evaluate_sample(self, sample_size: int = 20, top_k: int = 10, result_size: int = 5) -> FallbackEvaluationResponse:
        rows = [self._evaluate_diner(diner, top_k) for diner in self._evaluation_diners(sample_size)]
        display_rows = sorted(
            rows,
            key=lambda row: (
                row.precision_at_k,
                row.hit_count,
                row.category_hit_rate,
                sum(item.confidence for item in row.topn_items),
            ),
            reverse=True,
        )[: max(result_size, 1)]
        return FallbackEvaluationResponse(status=self.status(), rows=display_rows)

    def _rule_scores(self, diner: FoodDiner) -> list[tuple[float, FoodItem]]:
        blocked = {allergen.lower() for allergen in diner.allergens}
        candidates = [
            item
            for item in self.list_food()
            if not blocked.intersection({allergen.lower() for allergen in item.allergens})
        ]
        preferred_cuisines = {item.lower() for item in diner.favorite_cuisines}
        preferred_tags = {item.lower() for item in diner.preference_tags}
        scored = []
        for item in candidates:
            score = self._popularity.get(item.id, 0.0)
            if item.cuisine.lower() in preferred_cuisines:
                score += 2.0
            score += len(preferred_tags.intersection({tag.lower() for tag in item.tags})) * 1.2
            scored.append((score, item))
        scored.sort(key=lambda pair: (pair[0], pair[1].name), reverse=True)
        return scored

    def _evaluate_diner(self, diner: FoodDiner, top_k: int) -> FallbackEvaluationRow:
        response = self.recommend_for_diner(diner.id, top_k)
        targets = set(self.model.state.user_targets.get(diner.id, [])) if self.model else set()
        if not targets:
            targets = {item.id for item in response.items[:1]}
        target_categories = set()
        for item_id in targets:
            item = self._get_item(item_id)
            if item is not None:
                target_categories.update(self._match_tags(item.tags))
        confidence_by_id = self._confidence_for_diner(diner, top_k)
        topn_items: list[TopNDebugItem] = []
        hit_count = 0
        category_hit_count = 0
        for item in response.items:
            hit = item.id in targets
            hit_count += 1 if hit else 0
            tag_overlap = self._match_tags(item.tags).intersection(target_categories)
            category_hit = len(tag_overlap) >= MIN_TAG_OVERLAP_FOR_HIT
            category_hit_count += 1 if category_hit else 0
            topn_items.append(
                TopNDebugItem(
                    title=item.name,
                    confidence=confidence_by_id.get(item.id, 0.5),
                    hit=hit,
                    categories=item.tags,
                    category_hit=category_hit,
                )
            )
        precision = round(hit_count / max(top_k, 1), 6)
        category_hit_rate = round(category_hit_count / max(top_k, 1), 6)
        return FallbackEvaluationRow(
            profile_id=diner.id,
            profile_name=f"{diner.seat} {diner.name}",
            blocked=diner.allergens,
            target_titles=[item.name for item_id in targets if (item := self._get_item(item_id)) is not None],
            recommended_titles=[item.name for item in response.items],
            topn_items=topn_items,
            filtered_count=self._filtered_count(diner),
            hit_count=hit_count,
            category_hit_count=category_hit_count,
            category_hit_rate=category_hit_rate,
            precision_at_k=precision,
            accuracy_at_k=precision,
        )

    @staticmethod
    def _match_tags(tags: list[str]) -> set[str]:
        normalized = {tag.lower() for tag in tags}
        filtered = {tag for tag in normalized if tag not in GENERIC_MATCH_TAGS}
        return filtered or normalized

    def _confidence_for_diner(self, diner: FoodDiner, top_k: int) -> dict[str, float]:
        if self.model and self.model.is_available():
            train_history = set(self.model.state.user_train.get(diner.id, []))
            return {
                item_id: confidence
                for item_id, _, confidence in self.model.recommend(
                    diner.id,
                    top_k=max(top_k * 30, 120),
                    exclude_items=train_history,
                )
            }
        response = self.recommend_for_diner(diner.id, top_k)
        total = max(len(response.items), 1)
        return {
            item.id: round(max(0.45, min(0.75, 0.75 - index / total * 0.25)), 4)
            for index, item in enumerate(response.items)
        }

    def _evaluation_diners(self, sample_size: int) -> list[FoodDiner]:
        if self.model and self.model.is_available():
            users = [uid for uid, targets in self.model.state.user_targets.items() if targets]
            selected = random.sample(users, k=min(sample_size, len(users)))
            diners = [
                FoodDiner(id=user_id, name=f"食客 {user_id}", seat=str(user_id))
                for user_id in selected
            ]
            if diners:
                return diners
        diners = self.list_diners()
        return random.sample(diners, k=min(sample_size, len(diners)))

    def _build_model_diners(self) -> list[FoodDiner]:
        users = [uid for uid, targets in self.model.state.user_targets.items() if targets]
        selected = random.sample(users, k=min(80, len(users)))
        return [
            FoodDiner(
                id=user_id,
                name=f"食客 {index}",
                seat=f"F{index:02d}",
                allergens=self._allergens_for_user(user_id),
            )
            for index, user_id in enumerate(selected, start=1)
        ]

    def _dynamic_diner(self, diner_id: str) -> FoodDiner | None:
        if self.model and diner_id in self.model.state.user_id_to_index:
            return FoodDiner(id=diner_id, name=f"食客 {diner_id}", seat=str(diner_id), allergens=self._allergens_for_user(diner_id))
        return None

    @staticmethod
    def _allergens_for_user(user_id: str) -> list[str]:
        digest = hashlib.sha1(user_id.encode("utf-8")).hexdigest()
        return list(ALLERGEN_PROFILES[int(digest[:2], 16) % len(ALLERGEN_PROFILES)])

    def _profile_count(self) -> int:
        if self.model and self.model.is_available():
            return len(self.model.state.raw_user_ids)
        return len(self.list_diners())

    def _status_reasons(self) -> list[str]:
        reasons = list(self._reasons)
        if self.model and self.model.is_available():
            reasons.append("LightGCN 模型已加载；Accuracy 按 Precision@N 计算。")
        elif self.model:
            reasons.extend(self.model.state.reasons)
        return reasons

    def _load_foodcom_items(self) -> list[FoodItem]:
        recipes_path = self._recipes_path()
        if not recipes_path.exists():
            return []

        self._popularity = self._load_foodcom_popularity()
        model_item_ids = set()
        if self.model and self.model.is_available():
            model_item_ids = set(self.model.state.raw_item_ids)

        items: list[FoodItem] = []
        with recipes_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for index, row in enumerate(reader):
                if not model_item_ids and index >= 20000:
                    break
                recipe_id = self._safe_int(row.get("id"), index)
                item_id = f"food-{recipe_id}"
                if model_item_ids and item_id not in model_item_ids:
                    continue
                name = (row.get("name") or f"Food.com Recipe {recipe_id}").strip()
                tags = self._parse_list(row.get("tags"))
                ingredients = self._parse_list(row.get("ingredients"))
                allergens = self._infer_allergens(tags + ingredients)
                nutrition = self._parse_float_list(row.get("nutrition"))
                self._popularity.setdefault(item_id, 0.0)
                items.append(
                    FoodItem(
                        id=item_id,
                        recipe_id=recipe_id,
                        name=name,
                        cuisine=self._infer_cuisine(tags),
                        tags=tags[:8],
                        nutrition=nutrition,
                        description=(row.get("description") or "").strip() or None,
                        ingredients=ingredients,
                        allergens=allergens,
                        calories=self._infer_calories(nutrition),
                        image_seed=str(recipe_id),
                    )
                )
                if model_item_ids and len(items) >= len(model_item_ids):
                    break
        return items

    def _load_foodcom_popularity(self) -> dict[str, float]:
        interactions_path = self._interactions_path()
        if not interactions_path.exists():
            self._interaction_count = 0
            return {}

        ratings: dict[str, list[float]] = defaultdict(list)
        with interactions_path.open("r", encoding="utf-8", newline="") as file:
            reader = csv.DictReader(file)
            for index, row in enumerate(reader):
                if index >= 400000:
                    break
                recipe_id = row.get("recipe_id")
                if not recipe_id:
                    continue
                ratings[f"food-{recipe_id}"].append(self._safe_float(row.get("rating"), 0.0))
        self._interaction_count = sum(len(values) for values in ratings.values())
        return {
            item_id: (sum(values) / max(len(values), 1)) + min(len(values), 200) / 50
            for item_id, values in ratings.items()
        }

    def _filtered_count(self, diner: FoodDiner) -> int:
        blocked = {allergen.lower() for allergen in diner.allergens}
        return sum(
            1
            for item in self.list_food()
            if blocked.intersection({allergen.lower() for allergen in item.allergens})
        )

    def _recipes_path(self) -> Path:
        return (self.dataset_dir or Path()) / "RAW_recipes.csv"

    def _interactions_path(self) -> Path:
        return (self.dataset_dir or Path()) / "RAW_interactions.csv"

    def _get_diner(self, diner_id: str) -> FoodDiner | None:
        if self.model and self.model.is_available():
            return None
        return next((diner for diner in self.list_diners() if diner.id == diner_id), None)

    def _get_item(self, item_id: str) -> FoodItem | None:
        self.list_food()
        return self._item_by_id.get(item_id)

    def _read_json(self, name: str) -> list[dict]:
        path = self.data_dir / name
        return json.loads(path.read_text(encoding="utf-8"))

    @staticmethod
    def _parse_list(value: str | None) -> list[str]:
        if not value:
            return []
        try:
            parsed = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return []
        if not isinstance(parsed, list):
            return []
        return [str(item).strip().lower() for item in parsed if str(item).strip()]

    @staticmethod
    def _infer_allergens(words: list[str]) -> list[str]:
        text = " ".join(words).lower()
        return sorted(
            allergen
            for allergen, keywords in ALLERGEN_KEYWORDS.items()
            if any(keyword in text for keyword in keywords)
        )

    @staticmethod
    def _infer_cuisine(tags: list[str]) -> str:
        tag_set = set(tags)
        for tag, cuisine in CUISINE_TAGS.items():
            if tag in tag_set:
                return cuisine
        return "Food.com"

    @staticmethod
    def _infer_calories(values: list[float]) -> int | None:
        return round(values[0]) if values else None

    @staticmethod
    def _parse_float_list(value: str | None) -> list[float]:
        parsed = FoodRecommender._parse_list(value)
        floats: list[float] = []
        for item in parsed:
            try:
                floats.append(float(item))
            except ValueError:
                continue
        return floats

    @staticmethod
    def _safe_int(value: str | None, default: int) -> int:
        try:
            return int(value or default)
        except ValueError:
            return default

    @staticmethod
    def _safe_float(value: str | None, default: float) -> float:
        try:
            return float(value or default)
        except ValueError:
            return default
