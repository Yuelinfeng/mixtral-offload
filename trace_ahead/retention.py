"""Online, request-scoped retention values for expert-cache eviction."""
from __future__ import annotations

import heapq
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterable, Mapping

from .future_use import FutureUse
from .loader import TraceRequest


Key = tuple[int, int]


@dataclass(frozen=True)
class RetentionValue:
    prefill: float
    history: float
    prediction: float
    total: float


class OnlineRetentionManager:
    """Combine Prefill prior, decayed decode history, and active predictions.

    Prefill and decode history are reset at every request boundary.  Cache
    residency itself remains global, matching the simulator's serving model.
    History uses lazy per-layer exponential decay, so no future route is read.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        decay: float = 0.9,
        prefill_weight: float = 1.0,
        history_weight: float = 1.0,
        prediction_weight: float = 0.0,
    ) -> None:
        if not 0.0 <= decay < 1.0:
            raise ValueError("retention decay must be in [0, 1)")
        if min(prefill_weight, history_weight, prediction_weight) < 0:
            raise ValueError("retention weights must be non-negative")
        self.num_layers = num_layers
        self.decay = decay
        self.prefill_weight = prefill_weight
        self.history_weight = history_weight
        self.prediction_weight = prediction_weight
        self.prefill_prior: dict[Key, float] = {}
        self.history_state: dict[Key, tuple[float, int]] = {}
        self.layer_steps = [0] * num_layers

    def begin_request(self, request: TraceRequest) -> None:
        counts: dict[Key, int] = defaultdict(int)
        for token_index in range(request.prefill_tokens):
            for layer in range(self.num_layers):
                for expert in request.route(token_index, layer):
                    counts[(layer, expert)] += 1
        denominator = max(1, request.prefill_tokens)
        self.prefill_prior = {
            key: count / denominator for key, count in counts.items()
        }
        self.history_state = {}
        self.layer_steps = [0] * self.num_layers

    def _history_value(self, key: Key) -> float:
        value, updated_step = self.history_state.get(key, (0.0, 0))
        elapsed = self.layer_steps[key[0]] - updated_step
        if elapsed > 0:
            value *= self.decay**elapsed
        # Convert discounted selection count to an approximate per-token
        # selection probability.  A repeatedly selected expert approaches 1.
        return min(1.0, max(0.0, (1.0 - self.decay) * value))

    def observe_route(self, layer: int, experts: Iterable[int]) -> None:
        self.layer_steps[layer] += 1
        step = self.layer_steps[layer]
        for expert in experts:
            key = (layer, expert)
            value, updated_step = self.history_state.get(key, (0.0, 0))
            value *= self.decay ** (step - updated_step)
            self.history_state[key] = (value + 1.0, step)

    def value(
        self,
        key: Key,
        *,
        future: FutureUse | None = None,
        now: float,
    ) -> RetentionValue:
        prefill = min(1.0, max(0.0, self.prefill_prior.get(key, 0.0)))
        history = self._history_value(key)
        prediction = 0.0
        if future is not None and future.retention_active and (
            future.context is not None
            or future.expiry_time is None
            or future.expiry_time > now
        ):
            prediction = min(1.0, max(0.0, future.probability))
        total = (
            self.prefill_weight * prefill
            + self.history_weight * history
            + self.prediction_weight * prediction
        )
        return RetentionValue(prefill, history, prediction, total)


class RetentionHeapIndex:
    """Incremental global victim index keyed by exact retention value.

    Signal values are refreshed only when their online inputs change.  Each
    exact score owns an LRU heap, while a second heap selects the lowest active
    score.  Stale heap records are removed lazily, making touches and signal
    updates logarithmic without reading future routes.
    """

    def __init__(self, manager: OnlineRetentionManager) -> None:
        self.manager = manager
        self.scores: dict[Key, float] = {}
        self.layer_members: dict[int, set[Key]] = defaultdict(set)
        self.bucket_members: dict[float, set[Key]] = defaultdict(set)
        self.bucket_lru: dict[float, list[tuple[float, int, int, int]]] = defaultdict(list)
        self.score_heap: list[float] = []
        self.active_scores: set[float] = set()
        self.lru_versions: dict[Key, int] = {}
        self.last_used: dict[Key, float] = {}

    def _activate_score(self, score: float) -> None:
        if score not in self.active_scores:
            self.active_scores.add(score)
            heapq.heappush(self.score_heap, score)
            if len(self.score_heap) > max(64, 4 * len(self.active_scores)):
                self.score_heap = list(self.active_scores)
                heapq.heapify(self.score_heap)

    def _compact_bucket(self, score: float) -> None:
        """Bound lazy LRU records without changing the active ordering."""
        members = self.bucket_members.get(score)
        bucket = self.bucket_lru.get(score)
        if not members or bucket is None:
            return
        if len(bucket) <= max(64, 4 * len(members)):
            return
        compacted = [
            (
                self.last_used.get(key, float("-inf")),
                key[0],
                key[1],
                self.lru_versions[key],
            )
            for key in members
            if key in self.lru_versions
        ]
        heapq.heapify(compacted)
        self.bucket_lru[score] = compacted

    def _deactivate_empty_score(self, score: float) -> None:
        """Release stale records when the last member leaves a score bucket."""
        members = self.bucket_members.get(score)
        if members:
            self._compact_bucket(score)
            return
        self.active_scores.discard(score)
        self.bucket_members.pop(score, None)
        self.bucket_lru.pop(score, None)

    def _push_lru(self, key: Key, score: float) -> None:
        version = self.lru_versions.get(key, 0) + 1
        self.lru_versions[key] = version
        heapq.heappush(
            self.bucket_lru[score],
            (self.last_used.get(key, float("-inf")), key[0], key[1], version),
        )
        self._compact_bucket(score)

    def _set_score(self, key: Key, score: float) -> None:
        old_score = self.scores.get(key)
        if old_score == score:
            return
        if old_score is not None:
            members = self.bucket_members[old_score]
            members.discard(key)
            self._deactivate_empty_score(old_score)
        self.scores[key] = score
        self.bucket_members[score].add(key)
        self._activate_score(score)
        self._push_lru(key, score)

    def add(
        self,
        key: Key,
        *,
        future: FutureUse | None,
        now: float,
        last_used: float,
    ) -> None:
        self.layer_members[key[0]].add(key)
        self.last_used[key] = last_used
        score = self.manager.value(key, future=future, now=now).total
        self._set_score(key, score)

    def remove(self, key: Key) -> None:
        score = self.scores.pop(key, None)
        if score is not None:
            members = self.bucket_members[score]
            members.discard(key)
            self._deactivate_empty_score(score)
        self.layer_members[key[0]].discard(key)
        self.last_used.pop(key, None)
        self.lru_versions.pop(key, None)

    def touch(self, key: Key, *, last_used: float) -> None:
        score = self.scores.get(key)
        if score is None:
            return
        self.last_used[key] = last_used
        self._push_lru(key, score)

    def refresh(
        self,
        key: Key,
        *,
        future: FutureUse | None,
        now: float,
    ) -> None:
        if key not in self.scores:
            return
        self._set_score(key, self.manager.value(key, future=future, now=now).total)

    def refresh_layer(
        self,
        layer: int,
        *,
        futures: Mapping[Key, FutureUse],
        now: float,
    ) -> None:
        for key in tuple(self.layer_members.get(layer, ())):
            self.refresh(key, future=futures.get(key), now=now)

    def refresh_all(
        self,
        *,
        futures: Mapping[Key, FutureUse],
        now: float,
    ) -> None:
        for key in tuple(self.scores):
            self.refresh(key, future=futures.get(key), now=now)

    def choose_victim(self, protected: set[Key]) -> tuple[Key | None, int]:
        """Return the global minimum score/LRU victim and examined count."""
        held_scores: list[float] = []
        examined = 0
        victim: Key | None = None
        while self.score_heap:
            score = heapq.heappop(self.score_heap)
            if score not in self.active_scores:
                continue
            bucket = self.bucket_lru[score]
            held_entries: list[tuple[float, int, int, int]] = []
            while bucket:
                record = heapq.heappop(bucket)
                last_used, layer, expert, version = record
                key = (layer, expert)
                if (
                    key not in self.bucket_members[score]
                    or self.scores.get(key) != score
                    or self.lru_versions.get(key) != version
                    or self.last_used.get(key) != last_used
                ):
                    continue
                examined += 1
                if key in protected:
                    held_entries.append(record)
                    continue
                victim = key
                break
            for record in held_entries:
                heapq.heappush(bucket, record)
            if victim is not None:
                if self.bucket_members[score]:
                    heapq.heappush(self.score_heap, score)
                break
            held_scores.append(score)
        for score in held_scores:
            if score in self.active_scores:
                heapq.heappush(self.score_heap, score)
        return victim, examined
