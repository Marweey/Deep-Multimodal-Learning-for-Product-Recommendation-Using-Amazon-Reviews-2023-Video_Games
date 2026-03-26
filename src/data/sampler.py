from __future__ import annotations

import random
from typing import Iterable


class NegativeSampler:
    def __init__(self, num_items: int, user_seen_items: dict[int, list[int]], seed: int = 42) -> None:
        self.num_items = num_items
        self.user_seen_items = {u: set(v) for u, v in user_seen_items.items()}
        self.rng = random.Random(seed)

    def sample(self, user_id: int, positive_item: int, num_negatives: int) -> list[int]:
        seen = self.user_seen_items.get(user_id, set()).union({positive_item})
        negatives: list[int] = []
        while len(negatives) < num_negatives:
            candidate = self.rng.randint(1, self.num_items)
            if candidate not in seen:
                negatives.append(candidate)
        return negatives
