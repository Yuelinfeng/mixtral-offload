"""Offline cache-transfer bounds for decode-only MoE traces."""
from __future__ import annotations

import math
import heapq
from collections import OrderedDict, defaultdict, deque
from dataclasses import dataclass
from typing import Iterable, Sequence

from .loader import TraceRequest


Key = tuple[int, int]
Event = tuple[Key, ...]


@dataclass(frozen=True)
class CacheBound:
    policy: str
    capacity: int
    accesses: int
    misses: int
    hits: int
    evictions: int

    @property
    def hit_rate(self) -> float:
        return self.hits / max(1, self.accesses)


def decode_events(requests: Iterable[TraceRequest]) -> list[Event]:
    events: list[Event] = []
    for request in requests:
        for token_index in range(request.prefill_tokens, request.num_tokens):
            for layer_id in range(request.num_layers):
                events.append(
                    tuple(
                        (layer_id, expert_id)
                        for expert_id in request.route(token_index, layer_id)
                    )
                )
    return events


def lru_bound(events: Sequence[Event], capacity: int) -> CacheBound:
    resident: OrderedDict[Key, None] = OrderedDict()
    accesses = misses = hits = evictions = 0
    for event in events:
        for key in event:
            accesses += 1
            if key in resident:
                hits += 1
                resident.move_to_end(key)
                continue
            misses += 1
            if capacity <= 0:
                continue
            if len(resident) >= capacity:
                resident.popitem(last=False)
                evictions += 1
            resident[key] = None
    return CacheBound("lru", capacity, accesses, misses, hits, evictions)


def belady_bound(events: Sequence[Event], capacity: int) -> CacheBound:
    """Return an event-safe offline Belady lower bound on demand loads.

    All experts required by the current layer event are protected while its
    misses are admitted because the layer cannot execute until the complete
    routed set is ready.
    """
    future_positions: dict[Key, deque[int]] = defaultdict(deque)
    for position, event in enumerate(events):
        for key in event:
            future_positions[key].append(position)

    resident: set[Key] = set()
    farthest_heap: list[tuple[float, Key]] = []

    def next_position(key: Key) -> float:
        positions = future_positions[key]
        return float(positions[0]) if positions else math.inf

    def push_next_use(key: Key) -> None:
        heapq.heappush(farthest_heap, (-next_position(key), key))

    def pop_farthest(protected: set[Key]) -> Key:
        deferred: list[tuple[float, Key]] = []
        while farthest_heap:
            item = heapq.heappop(farthest_heap)
            negated_position, key = item
            if key not in resident or negated_position != -next_position(key):
                continue
            if key in protected:
                deferred.append(item)
                continue
            for protected_item in deferred:
                heapq.heappush(farthest_heap, protected_item)
            return key
        for protected_item in deferred:
            heapq.heappush(farthest_heap, protected_item)
        candidates = resident - protected
        if not candidates:
            candidates = set(resident)
        if not candidates:
            raise ValueError("cannot evict from an empty cache")
        return max(candidates, key=lambda key: (next_position(key), key))

    accesses = misses = hits = evictions = 0
    for position, event in enumerate(events):
        required = set(event)
        for key in event:
            positions = future_positions[key]
            if not positions or positions[0] != position:
                raise ValueError("future-use index is inconsistent with trace order")
            positions.popleft()
            accesses += 1
            if key in resident:
                hits += 1
                push_next_use(key)
            else:
                misses += 1

        if capacity <= 0:
            continue
        for key in event:
            if key in resident:
                continue
            while len(resident) >= capacity:
                victim = pop_farthest(required)
                resident.remove(victim)
                evictions += 1
            resident.add(key)
            push_next_use(key)
    return CacheBound("belady", capacity, accesses, misses, hits, evictions)
