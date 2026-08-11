"""Deterministic, online-valid predictors for discrete expert traces."""
from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from .loader import TraceRequest


@dataclass(frozen=True)
class Prediction:
    request_id: str
    token_index: int
    release_layer: int
    target_layer: int
    ahead: int
    predicted_experts: tuple[int, ...]
    scores: tuple[float, ...]
    predictor: str
    release_time: float | None = None
    deadline: float | None = None

    def as_dict(self) -> dict[str, object]:
        return {
            "request_id": self.request_id,
            "token_index": self.token_index,
            "release_layer": self.release_layer,
            "target_layer": self.target_layer,
            "ahead": self.ahead,
            "predicted_experts": list(self.predicted_experts),
            "scores": list(self.scores),
            "predictor": self.predictor,
            "release_time": self.release_time,
            "deadline": self.deadline,
        }


def _top(scores: Sequence[float], k: int) -> tuple[tuple[int, ...], tuple[float, ...]]:
    values = np.asarray(scores, dtype=np.float64)
    if k <= 0 or values.size == 0:
        return (), ()
    k = min(k, values.size)
    # Select in O(n) while preserving the original deterministic tie break:
    # descending score, then ascending expert id.  argpartition alone is not
    # sufficient because it may select arbitrary members of a cutoff tie.
    cutoff = float(np.partition(values, values.size - k)[values.size - k])
    higher = np.flatnonzero(values > cutoff)
    tied = np.flatnonzero(values == cutoff)[: k - len(higher)]
    selected = np.concatenate((higher, tied))
    order = sorted(selected.tolist(), key=lambda i: (-float(values[i]), i))
    return tuple(order), tuple(float(scores[i]) for i in order)


def _normalize(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if values.size == 0:
        return values
    lo = float(values.min())
    hi = float(values.max())
    if hi <= lo:
        return np.ones_like(values) if hi > 0 else np.zeros_like(values)
    return (values - lo) / (hi - lo)


class Predictor:
    name = "predictor"

    def predict(
        self,
        request: TraceRequest,
        token_index: int,
        release_layer: int,
        target_layer: int,
        prefetch_k: int,
    ) -> Prediction:
        raise NotImplementedError

    def _prediction(
        self,
        request: TraceRequest,
        token_index: int,
        release_layer: int,
        target_layer: int,
        prefetch_k: int,
        scores: Sequence[float],
    ) -> Prediction:
        experts, values = _top(scores, prefetch_k)
        return Prediction(
            request_id=request.request_id,
            token_index=token_index,
            release_layer=release_layer,
            target_layer=target_layer,
            ahead=target_layer - release_layer,
            predicted_experts=experts,
            scores=values,
            predictor=self.name,
        )


class RandomPredictor(Predictor):
    name = "random"

    def __init__(self, num_experts: int, seed: int = 0) -> None:
        self.num_experts = num_experts
        self.seed = seed

    def predict(self, request, token_index, release_layer, target_layer, prefetch_k):
        key = f"{self.seed}|{request.request_id}|{token_index}|{release_layer}|{target_layer}|{prefetch_k}"
        digest = hashlib.sha256(key.encode("utf-8")).digest()
        rng = random.Random(int.from_bytes(digest[:8], "big"))
        experts = tuple(rng.sample(range(self.num_experts), prefetch_k))
        return Prediction(
            request_id=request.request_id,
            token_index=token_index,
            release_layer=release_layer,
            target_layer=target_layer,
            ahead=target_layer - release_layer,
            predicted_experts=experts,
            scores=tuple(float(prefetch_k - i) for i in range(prefetch_k)),
            predictor=self.name,
        )


class OraclePredictor(Predictor):
    name = "oracle"

    def predict(self, request, token_index, release_layer, target_layer, prefetch_k):
        actual = request.route(token_index, target_layer)
        experts = tuple(actual[:prefetch_k])
        return Prediction(
            request_id=request.request_id,
            token_index=token_index,
            release_layer=release_layer,
            target_layer=target_layer,
            ahead=target_layer - release_layer,
            predicted_experts=experts,
            scores=tuple(float(prefetch_k - i) for i in range(len(experts))),
            predictor="Oracle-Future-Route",
        )


class StaticPopularityPredictor(Predictor):
    name = "static"

    def __init__(self, counts: np.ndarray, alpha: float = 1.0) -> None:
        self.counts = counts.astype(np.float64, copy=False)
        self.alpha = alpha
        denominators = self.counts.sum(axis=1, keepdims=True) + alpha * self.counts.shape[1]
        self.probabilities = (self.counts + alpha) / denominators

    @classmethod
    def fit(cls, requests: Iterable[TraceRequest], num_layers: int, num_experts: int, alpha: float = 1.0):
        counts = np.zeros((num_layers, num_experts), dtype=np.float64)
        for request in requests:
            for token_routes in request.routes:
                for layer_id, route in enumerate(token_routes):
                    for expert_id in route:
                        counts[layer_id, expert_id] += 1.0
        return cls(counts, alpha=alpha)

    def scores(self, target_layer: int) -> np.ndarray:
        return self.probabilities[target_layer]

    def predict(self, request, token_index, release_layer, target_layer, prefetch_k):
        return self._prediction(request, token_index, release_layer, target_layer, prefetch_k, self.scores(target_layer))


class PrefillPopularityPredictor(Predictor):
    name = "prefill"

    def __init__(self, num_experts: int, alpha: float = 1.0) -> None:
        self.num_experts = num_experts
        self.alpha = alpha
        self._cache: dict[tuple[str, int], np.ndarray] = {}

    def scores(self, request: TraceRequest, target_layer: int) -> np.ndarray:
        key = (request.request_id, target_layer)
        if key not in self._cache:
            counts = np.zeros(self.num_experts, dtype=np.float64)
            for token_index in range(request.prefill_tokens):
                for expert_id in request.route(token_index, target_layer):
                    counts[expert_id] += 1.0
            self._cache[key] = (counts + self.alpha) / (counts.sum() + self.alpha * self.num_experts)
        return self._cache[key]

    def predict(self, request, token_index, release_layer, target_layer, prefetch_k):
        return self._prediction(
            request, token_index, release_layer, target_layer, prefetch_k, self.scores(request, target_layer)
        )


class LastTokenPredictor(Predictor):
    name = "last_token"

    def __init__(self, num_experts: int) -> None:
        self.num_experts = num_experts

    def predict(self, request, token_index, release_layer, target_layer, prefetch_k):
        source_index = max(0, token_index - 1)
        scores = np.zeros(self.num_experts, dtype=np.float64)
        for rank, expert_id in enumerate(request.route(source_index, target_layer)):
            scores[expert_id] = float(len(request.route(source_index, target_layer)) - rank)
        return self._prediction(request, token_index, release_layer, target_layer, prefetch_k, scores)


class TokenHistoryPredictor(Predictor):
    name = "token_history"

    def __init__(self, num_experts: int, window: int = 4, decay: float = 0.5) -> None:
        self.num_experts = num_experts
        self.window = window
        self.decay = decay

    def scores(self, request: TraceRequest, token_index: int, target_layer: int) -> np.ndarray:
        scores = np.zeros(self.num_experts, dtype=np.float64)
        start = max(0, token_index - self.window)
        for history_index in range(token_index - 1, start - 1, -1):
            age = token_index - 1 - history_index
            weight = self.decay**age
            for expert_id in request.route(history_index, target_layer):
                scores[expert_id] += weight
        return scores

    def predict(self, request, token_index, release_layer, target_layer, prefetch_k):
        scores = self.scores(request, token_index, target_layer)
        return self._prediction(request, token_index, release_layer, target_layer, prefetch_k, scores)


class TransitionPredictor(Predictor):
    name = "transition"
    MODEL_SCHEMA_VERSION = "trace_ahead_transition_counts_v1"

    def __init__(
        self,
        pair_counts: Mapping[tuple[int, int], np.ndarray],
        num_experts: int,
        alpha: float = 1.0,
        aggregation: str = "mean",
    ) -> None:
        self.pair_counts = dict(pair_counts)
        self.num_experts = num_experts
        self.alpha = alpha
        self.aggregation = aggregation
        self.pair_probabilities = {
            pair: (counts.astype(np.float64, copy=False) + alpha)
            / (
                counts.sum(axis=1, keepdims=True, dtype=np.float64)
                + alpha * num_experts
            )
            for pair, counts in self.pair_counts.items()
        }

    @classmethod
    def fit(
        cls,
        requests: Iterable[TraceRequest],
        num_layers: int,
        num_experts: int,
        ahead_values: Iterable[int],
        alpha: float = 1.0,
        aggregation: str = "mean",
    ):
        pairs = sorted(
            (source, source + ahead)
            for ahead in set(ahead_values)
            for source in range(num_layers - ahead)
        )
        route_arrays = [np.asarray(request.routes, dtype=np.int16) for request in requests]
        if route_arrays:
            routes = np.concatenate(route_arrays, axis=0)
        else:
            routes = np.empty((0, num_layers, 0), dtype=np.int16)
        counts = {}
        for source_layer, target_layer in pairs:
            source = routes[:, source_layer, :, None].astype(np.int64, copy=False)
            target = routes[:, target_layer, None, :].astype(np.int64, copy=False)
            pair_ids = (source * num_experts + target).reshape(-1)
            pair_counts = np.bincount(
                pair_ids, minlength=num_experts * num_experts
            ).reshape(num_experts, num_experts)
            if pair_counts.max(initial=0) > np.iinfo(np.uint32).max:
                raise OverflowError("transition count exceeds uint32 model format")
            counts[(source_layer, target_layer)] = pair_counts.astype(np.uint32)
        return cls(counts, num_experts, alpha=alpha, aggregation=aggregation)

    def save_counts(self, path: str | Path) -> None:
        """Save train-derived counts so validation scans never refit on routes."""
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        pairs = sorted(self.pair_counts)
        counts = np.stack([self.pair_counts[pair] for pair in pairs], axis=0)
        np.savez_compressed(
            output,
            schema_version=np.asarray(self.MODEL_SCHEMA_VERSION),
            num_experts=np.asarray(self.num_experts, dtype=np.int64),
            source_layers=np.asarray([pair[0] for pair in pairs], dtype=np.int16),
            target_layers=np.asarray([pair[1] for pair in pairs], dtype=np.int16),
            counts=counts.astype(np.uint32, copy=False),
        )

    @classmethod
    def load_counts(
        cls,
        path: str | Path,
        *,
        alpha: float = 1.0,
        aggregation: str = "mean",
    ) -> "TransitionPredictor":
        with np.load(Path(path), allow_pickle=False) as payload:
            schema_version = str(payload["schema_version"].item())
            if schema_version != cls.MODEL_SCHEMA_VERSION:
                raise ValueError(
                    f"unsupported transition model schema {schema_version!r}; "
                    f"expected {cls.MODEL_SCHEMA_VERSION!r}"
                )
            num_experts = int(payload["num_experts"].item())
            source_layers = payload["source_layers"]
            target_layers = payload["target_layers"]
            raw_counts = payload["counts"]
            if not (
                len(source_layers) == len(target_layers) == len(raw_counts)
                and raw_counts.shape[1:] == (num_experts, num_experts)
            ):
                raise ValueError("invalid transition count model shape")
            counts = {
                (int(source), int(target)): raw_counts[index].copy()
                for index, (source, target) in enumerate(
                    zip(source_layers, target_layers)
                )
            }
        return cls(counts, num_experts, alpha=alpha, aggregation=aggregation)

    def scores(self, request: TraceRequest, token_index: int, release_layer: int, target_layer: int) -> np.ndarray:
        matrix = self.pair_probabilities.get((release_layer, target_layer))
        if matrix is None:
            return np.zeros(self.num_experts, dtype=np.float64)
        source = request.route(token_index, release_layer)
        values = matrix[np.asarray(source, dtype=np.int64)]
        if self.aggregation == "sum":
            return values.sum(axis=0)
        if self.aggregation == "max":
            return values.max(axis=0)
        if self.aggregation == "logsum":
            return np.log(values + np.finfo(np.float64).tiny).sum(axis=0)
        if self.aggregation != "mean":
            raise ValueError(f"unknown transition aggregation: {self.aggregation}")
        return values.mean(axis=0)

    def predict(self, request, token_index, release_layer, target_layer, prefetch_k):
        return self._prediction(
            request,
            token_index,
            release_layer,
            target_layer,
            prefetch_k,
            self.scores(request, token_index, release_layer, target_layer),
        )


class HybridPredictor(Predictor):
    name = "hybrid"

    def __init__(
        self,
        signals: Mapping[str, Predictor],
        num_experts: int,
        weights: Mapping[str, float] | None = None,
    ) -> None:
        self.signals = dict(signals)
        self.num_experts = num_experts
        self.weights = dict(weights or {name: 1.0 for name in self.signals})
        unknown = {
            name
            for name in set(self.weights) - set(self.signals)
            if float(self.weights[name]) != 0.0
        }
        if unknown:
            raise ValueError(f"hybrid weights contain unknown signals: {sorted(unknown)}")
        if any(float(value) < 0 for value in self.weights.values()):
            raise ValueError("hybrid weights must be non-negative")
        if not any(float(self.weights.get(name, 0.0)) > 0 for name in self.signals):
            raise ValueError("at least one hybrid weight must be positive")

    def predict(self, request, token_index, release_layer, target_layer, prefetch_k):
        combined: np.ndarray | None = None
        total_weight = 0.0
        for name, predictor in self.signals.items():
            weight = float(self.weights.get(name, 0.0))
            if weight <= 0.0:
                continue
            if isinstance(predictor, StaticPopularityPredictor):
                scores = predictor.scores(target_layer)
            elif isinstance(predictor, PrefillPopularityPredictor):
                scores = predictor.scores(request, target_layer)
            elif isinstance(predictor, TokenHistoryPredictor):
                scores = predictor.scores(request, token_index, target_layer)
            elif isinstance(predictor, TransitionPredictor):
                scores = predictor.scores(
                    request, token_index, release_layer, target_layer
                )
            else:
                prediction = predictor.predict(
                    request,
                    token_index,
                    release_layer,
                    target_layer,
                    self.num_experts,
                )
                scores = np.zeros(self.num_experts, dtype=np.float64)
                for expert_id, score in zip(
                    prediction.predicted_experts, prediction.scores
                ):
                    scores[expert_id] = score
            normalized = _normalize(scores)
            combined = normalized * weight if combined is None else combined + normalized * weight
            total_weight += weight
        if combined is None:
            combined = np.zeros(self.num_experts(request), dtype=np.float64)
        if total_weight:
            combined /= total_weight
        return self._prediction(request, token_index, release_layer, target_layer, prefetch_k, combined)


def build_predictors(
    names: Iterable[str],
    *,
    train_requests: Sequence[TraceRequest],
    num_layers: int,
    num_experts: int,
    ahead_values: Iterable[int],
    random_seed: int = 0,
    popularity_alpha: float = 1.0,
    transition_alpha: float = 1.0,
    transition_aggregation: str = "mean",
    history_window: int = 4,
    history_decay: float = 0.5,
    hybrid_weights: Mapping[str, float] | None = None,
    transition_predictor: TransitionPredictor | None = None,
) -> dict[str, Predictor]:
    requested = list(dict.fromkeys(names))
    result: dict[str, Predictor] = {}
    hybrid_requested = "hybrid" in requested
    hybrid_signals = ("static", "prefill", "token_history", "transition")
    active_hybrid_signals = tuple(
        name
        for name in hybrid_signals
        if hybrid_weights is None or float(hybrid_weights.get(name, 0.0)) > 0.0
    )
    if "static" in requested or (hybrid_requested and "static" in active_hybrid_signals):
        result["static"] = StaticPopularityPredictor.fit(
            train_requests, num_layers, num_experts, alpha=popularity_alpha
        )
    if "transition" in requested or (hybrid_requested and "transition" in active_hybrid_signals):
        if transition_predictor is None:
            transition_predictor = TransitionPredictor.fit(
                train_requests,
                num_layers,
                num_experts,
                ahead_values,
                alpha=transition_alpha,
                aggregation=transition_aggregation,
            )
        if transition_predictor.num_experts != num_experts:
            raise ValueError("transition model expert count does not match manifest")
        required_pairs = {
            (source, source + ahead)
            for ahead in ahead_values
            for source in range(num_layers - ahead)
        }
        missing_pairs = required_pairs - set(transition_predictor.pair_counts)
        if missing_pairs:
            raise ValueError(
                f"transition model is missing {len(missing_pairs)} required layer pairs"
            )
        result["transition"] = transition_predictor
    for name in requested:
        if name == "random":
            result[name] = RandomPredictor(num_experts, seed=random_seed)
        elif name == "oracle":
            result[name] = OraclePredictor()
        elif name == "static":
            pass
        elif name == "prefill":
            result[name] = PrefillPopularityPredictor(num_experts, alpha=popularity_alpha)
        elif name == "last_token":
            result[name] = LastTokenPredictor(num_experts)
        elif name == "token_history":
            result[name] = TokenHistoryPredictor(num_experts, history_window, history_decay)
        elif name == "transition":
            pass
        elif name == "hybrid":
            for signal_name in active_hybrid_signals:
                if signal_name not in result:
                    if signal_name == "prefill":
                        result[signal_name] = PrefillPopularityPredictor(num_experts, alpha=popularity_alpha)
                    elif signal_name == "token_history":
                        result[signal_name] = TokenHistoryPredictor(num_experts, history_window, history_decay)
            result[name] = HybridPredictor(
                {signal: result[signal] for signal in active_hybrid_signals},
                num_experts=num_experts,
                weights=hybrid_weights,
            )
        else:
            raise ValueError(f"unknown predictor: {name}")
    return result
