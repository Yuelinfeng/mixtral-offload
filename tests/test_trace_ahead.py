from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from trace_ahead.cache_upper_bound import belady_bound, lru_bound
from trace_ahead.future_use import FutureUse
from trace_ahead.loader import TraceRequest
from trace_ahead.layer_policy import LayerPolicyEntry, LayerPolicyTable, layer_policy_from_dict
from trace_ahead.metrics import paired_bootstrap_difference
from trace_ahead.policies import choose_victim, policy_spec, transfer_value
from trace_ahead.predictors import TransitionPredictor, _top, build_predictors
from trace_ahead.retention import OnlineRetentionManager, RetentionHeapIndex
from trace_ahead.schema import SchemaError, validate_trace_payload
from trace_ahead.simulator import TraceSimulator, load_prediction_events


class TraceAheadTests(unittest.TestCase):
    def test_top_selection_preserves_score_and_expert_tie_break(self):
        scores = np.asarray([0.2, 0.9, 0.9, 0.1, 0.9])
        experts, values = _top(scores, 2)
        self.assertEqual(experts, (1, 2))
        self.assertEqual(values, (0.9, 0.9))

    def test_transition_vectorized_fit_and_count_roundtrip(self):
        request = self._request()
        predictor = TransitionPredictor.fit(
            [request], num_layers=2, num_experts=2, ahead_values=(1,)
        )
        expected = np.zeros((2, 2), dtype=np.uint32)
        for token_routes in request.routes:
            expected[np.ix_(token_routes[0], token_routes[1])] += 1
        np.testing.assert_array_equal(predictor.pair_counts[(0, 1)], expected)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "transition_counts.npz"
            predictor.save_counts(path)
            loaded = TransitionPredictor.load_counts(path)
        np.testing.assert_array_equal(loaded.pair_counts[(0, 1)], expected)
        np.testing.assert_allclose(
            loaded.scores(request, 1, 0, 1),
            predictor.scores(request, 1, 0, 1),
        )

    def test_belady_cache_bound_beats_lru_on_known_sequence(self):
        events = (
            ((0, 0),),
            ((0, 1),),
            ((0, 2),),
            ((0, 0),),
            ((0, 1),),
            ((0, 2),),
        )
        lru = lru_bound(events, capacity=2)
        belady = belady_bound(events, capacity=2)
        self.assertEqual(lru.misses, 6)
        self.assertEqual(belady.misses, 4)
        self.assertGreater(belady.hit_rate, lru.hit_rate)

    def test_online_retention_combines_prefill_and_observed_history(self):
        request = TraceRequest(
            "retention",
            "retention.json",
            "retention.json",
            (((0,),), ((0,),), ((1,),)),
            2,
            1,
        )
        manager = OnlineRetentionManager(
            num_layers=1,
            decay=0.5,
            prefill_weight=1.0,
            history_weight=1.0,
        )
        manager.begin_request(request)
        self.assertEqual(manager.value((0, 0), now=0.0).prefill, 1.0)
        self.assertEqual(manager.value((0, 1), now=0.0).total, 0.0)
        manager.observe_route(0, (1,))
        self.assertEqual(manager.value((0, 1), now=0.0).history, 0.5)
        # The decode route was observed explicitly; begin_request itself only
        # inspected the request's prefill prefix.
        self.assertEqual(manager.value((0, 1), now=0.0).prefill, 0.0)

    def test_event_scoped_future_survives_time_stall_until_consumed(self):
        manager = OnlineRetentionManager(
            num_layers=1,
            prefill_weight=0.0,
            history_weight=0.0,
            prediction_weight=1.0,
        )
        future = FutureUse(
            0,
            0,
            0.8,
            1.0,
            1.0,
            0.8,
            "transition",
            1.0,
            context=("request", 1, 0),
        )
        self.assertEqual(manager.value((0, 0), future=future, now=100.0).prediction, 0.8)
        future.retention_active = False
        self.assertEqual(manager.value((0, 0), future=future, now=100.0).prediction, 0.0)

    def test_retention_eviction_keeps_high_prefill_value(self):
        request = TraceRequest(
            "retention-evict",
            "retention-evict.json",
            "retention-evict.json",
            (((0,),), ((0,),)),
            1,
            1,
        )
        simulator = TraceSimulator(
            num_layers=1,
            num_experts=3,
            top_k=1,
            policy="retention",
            cache_fraction=0.67,
            rho=1.0,
            retention_prefill_weight=1.0,
            retention_history_weight=0.0,
        )
        assert simulator.retention is not None
        simulator.retention.begin_request(request)
        simulator.resident.update({(0, 0), (0, 1)})
        simulator.last_used.update({(0, 0): 0.0, (0, 1): 1.0})
        simulator.lru_order[(0, 0)] = None
        simulator.lru_order[(0, 1)] = None
        self.assertTrue(simulator._evict_if_needed(future_aware=True))
        self.assertEqual(simulator.resident, {(0, 0)})
        self.assertEqual(simulator.manager_decisions, 1)

    def test_retention_heap_refreshes_history_and_respects_protection(self):
        request = TraceRequest(
            "heap",
            "heap.json",
            "heap.json",
            (((0,),), ((0,),)),
            1,
            1,
        )
        manager = OnlineRetentionManager(
            num_layers=1,
            decay=0.5,
            prefill_weight=0.0,
            history_weight=1.0,
        )
        manager.begin_request(request)
        index = RetentionHeapIndex(manager)
        index.add((0, 0), future=None, now=0.0, last_used=0.0)
        index.add((0, 1), future=None, now=0.0, last_used=1.0)
        victim, _ = index.choose_victim(set())
        self.assertEqual(victim, (0, 0))

        # Reinsert the popped victim record through a touch, then raise its
        # History value.  The other expert becomes the global minimum.
        index.touch((0, 0), last_used=0.0)
        manager.observe_route(0, (0,))
        index.refresh_layer(0, futures={}, now=1.0)
        victim, _ = index.choose_victim(set())
        self.assertEqual(victim, (0, 1))
        index.touch((0, 1), last_used=1.0)
        victim, examined = index.choose_victim({(0, 1)})
        self.assertEqual(victim, (0, 0))
        self.assertGreaterEqual(examined, 2)

    def test_retention_heap_compacts_lazy_touch_records(self):
        request = TraceRequest(
            "heap-compact",
            "heap-compact.json",
            "heap-compact.json",
            (((0,),), ((0,),)),
            1,
            1,
        )
        manager = OnlineRetentionManager(
            num_layers=1,
            decay=0.5,
            prefill_weight=0.0,
            history_weight=1.0,
        )
        manager.begin_request(request)
        index = RetentionHeapIndex(manager)
        index.add((0, 0), future=None, now=0.0, last_used=0.0)
        index.add((0, 1), future=None, now=0.0, last_used=1.0)
        for value in range(1000):
            index.touch((0, 0), last_used=float(value + 2))
        score = index.scores[(0, 0)]
        self.assertLessEqual(len(index.bucket_lru[score]), 64)
        victim, _ = index.choose_victim(set())
        self.assertEqual(victim, (0, 1))

        manager.observe_route(0, (0,))
        index.refresh_layer(0, futures={}, now=1.0)
        self.assertFalse(any(not members for members in index.bucket_members.values()))

    def test_prediction_only_retention_issues_no_prefetch(self):
        predictions = {
            ("synthetic", 1, 0, 1): {1: (1.0,)},
            ("synthetic", 2, 0, 1): {1: (1.0,)},
        }
        result = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="retention_transition",
            cache_fraction=1.0,
            rho=0.5,
            predictor_name="transition",
            ahead=1,
            prefetch_k=1,
            prediction_events=predictions,
            retention_prefill_weight=0.0,
            retention_history_weight=1.0,
            retention_prediction_weight=1.0,
        ).run([self._request()])
        self.assertEqual(result.prediction_candidates, 2)
        self.assertEqual(result.scheduled_prefetch_transfers, 0)
        self.assertEqual(result.prefetch_transfers, 0)

    def test_transition_future_protects_retention_victim(self):
        simulator = TraceSimulator(
            num_layers=1,
            num_experts=3,
            top_k=1,
            policy="retention_transition",
            cache_fraction=0.67,
            rho=1.0,
            retention_prefill_weight=0.0,
            retention_history_weight=0.0,
            retention_prediction_weight=1.0,
        )
        protected = (0, 0)
        unprotected = (0, 1)
        simulator.resident.update({protected, unprotected})
        simulator.last_used.update({protected: 0.0, unprotected: 1.0})
        simulator.lru_order[protected] = None
        simulator.lru_order[unprotected] = None
        simulator.future[protected] = FutureUse(
            0, 0, 1.0, 2.0, 2.0, 1.0, "transition", 2.0
        )
        self.assertTrue(simulator._evict_if_needed(future_aware=True))
        self.assertEqual(simulator.resident, {protected})

    def test_schema_rejects_duplicate_expert(self):
        payload = [{"0": [[0, 0]]}, {"0": [[1, 2]]}]
        with self.assertRaises(SchemaError):
            validate_trace_payload(payload)

    def test_schema_accepts_prefill_and_decode_shapes(self):
        payload = [{"0": [[0, 1], [1, 2]], "1": [[0, 1], [1, 2]]}, {"0": [[1, 2]], "1": [[0, 2]]}]
        shape = validate_trace_payload(payload)
        self.assertEqual((shape.num_layers, shape.num_experts, shape.top_k), (2, 3, 2))
        self.assertEqual((shape.prefill_tokens, shape.decode_tokens), (2, 1))

    def _request(self) -> TraceRequest:
        # Prefill is one token; the simulator intentionally replays decode only.
        routes = (
            ((0,), (0,)),
            ((0,), (1,)),
            ((0,), (1,)),
        )
        return TraceRequest("synthetic", "synthetic.json", "synthetic.json", routes, 1, 2)

    def test_demand_only_has_no_cache_hits(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="demand",
            cache_fraction=1.0,
            rho=0.5,
        )
        result = simulator.run([self._request()])
        self.assertEqual(result.demand_misses, 4)
        self.assertEqual(result.demand_transfers, 4)
        self.assertEqual(result.cache_hits, 0)

    def test_lru_reuses_resident_experts(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="lru",
            cache_fraction=1.0,
            rho=0.5,
        )
        result = simulator.run([self._request()])
        self.assertEqual(result.demand_misses, 2)
        self.assertEqual(result.demand_transfers, 2)
        self.assertEqual(result.cache_hits, 2)

    def test_request_metrics_preserve_aggregate_accounting(self):
        first = self._request()
        second = TraceRequest(
            "second",
            "second.json",
            "second.json",
            first.routes,
            first.prefill_tokens,
            first.decode_tokens,
        )
        result = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="lru",
            cache_fraction=1.0,
            rho=0.5,
        ).run([first, second])
        rows = result.request_dicts(expert_bytes=4)
        self.assertEqual([row["request_id"] for row in rows], ["synthetic", "second"])
        self.assertEqual(sum(row["decode_tokens"] for row in rows), result.decode_tokens)
        self.assertEqual(
            sum(row["total_time_normalized"] for row in rows), result.total_time
        )
        self.assertEqual(
            sum(row["demand_stall_time_normalized"] for row in rows),
            result.demand_stall_time,
        )
        self.assertEqual(
            sum(row["total_h2d_bytes"] for row in rows),
            result.as_dict(expert_bytes=4)["total_h2d_bytes"],
        )

    def test_paired_bootstrap_resamples_request_differences(self):
        comparison = paired_bootstrap_difference(
            [10.0, 20.0, 30.0],
            [9.0, 18.0, 27.0],
            seed=7,
            repeats=1000,
        )
        self.assertEqual(comparison["baseline_mean"], 20.0)
        self.assertEqual(comparison["candidate_mean"], 18.0)
        self.assertEqual(comparison["mean_difference"], -2.0)
        self.assertEqual(comparison["median_difference"], -2.0)
        self.assertEqual(comparison["relative_change_percent"], -10.0)
        self.assertLessEqual(
            comparison["difference_ci_low"], comparison["mean_difference"]
        )
        self.assertGreaterEqual(
            comparison["difference_ci_high"], comparison["mean_difference"]
        )

    def test_oracle_prefetch_is_timely_with_enough_ahead(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="oracle",
            cache_fraction=1.0,
            rho=0.5,
            predictor_name="Oracle-Future-Route",
            ahead=1,
            prefetch_k=1,
        )
        result = simulator.run([self._request()])
        self.assertGreaterEqual(result.timely_hits, 2)
        self.assertGreaterEqual(result.prefetch_transfers, 1)

    def test_track_a_action_aliases_have_explicit_contracts(self):
        retain = policy_spec("fixed_retain")
        self.assertTrue(retain.observe_predictions)
        self.assertFalse(retain.prefetch)
        self.assertTrue(retain.future_eviction)
        prefetch = policy_spec("fixed_prefetch")
        self.assertTrue(prefetch.prefetch)
        self.assertFalse(prefetch.future_admission)
        self.assertFalse(prefetch.future_eviction)
        admit = policy_spec("fixed_admit_prefetch")
        self.assertTrue(admit.prefetch)
        self.assertTrue(admit.future_admission)

    def test_predictor_latency_delays_forecast_information_and_copy(self):
        request = TraceRequest(
            "latency",
            "latency.json",
            "latency.json",
            (((0,), (0,)), ((0,), (1,)), ((0,), (1,))),
            1,
            2,
        )
        predictions = {
            ("latency", 1, 0, 1): {1: (1.0,)},
            ("latency", 2, 0, 1): {1: (1.0,)},
        }
        immediate = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="fixed_prefetch",
            cache_fraction=1.0,
            rho=0.5,
            predictor_name="transition",
            ahead=1,
            prefetch_k=1,
            predictor_latency=0.0,
            prediction_events=predictions,
        ).run([request])
        delayed = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="fixed_prefetch",
            cache_fraction=1.0,
            rho=0.5,
            predictor_name="transition",
            ahead=1,
            prefetch_k=1,
            predictor_latency=0.75,
            prediction_events=predictions,
        ).run([request])
        self.assertEqual(immediate.timely_hits, 2)
        self.assertEqual(delayed.timely_hits, 1)
        self.assertEqual(delayed.late_prefetch_hits, 1)
        self.assertGreater(delayed.total_time, immediate.total_time)

    def test_forecast_ready_after_target_cannot_protect_or_prefetch(self):
        request = TraceRequest(
            "too-late",
            "too-late.json",
            "too-late.json",
            (((0,), (0,)), ((0,), (1,)), ((0,), (1,))),
            1,
            2,
        )
        predictions = {
            ("too-late", 1, 0, 1): {1: (1.0,)},
            ("too-late", 2, 0, 1): {1: (1.0,)},
        }
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="fixed_retain",
            cache_fraction=1.0,
            rho=0.5,
            predictor_name="transition",
            ahead=1,
            prefetch_k=1,
            predictor_latency=2.0,
            prediction_events=predictions,
        )
        result = simulator.run([request])
        self.assertEqual(result.prefetch_transfers, 0)
        self.assertEqual(result.timely_hits, 0)
        self.assertEqual(result.late_forecast_candidates, 2)
        self.assertEqual(simulator.future, {})
        self.assertEqual(simulator.contexts, {})

    def test_negative_predictor_latency_is_rejected(self):
        with self.assertRaises(ValueError):
            TraceSimulator(
                num_layers=2,
                num_experts=2,
                top_k=1,
                policy="fixed_prefetch",
                cache_fraction=1.0,
                rho=0.5,
                predictor_latency=-0.1,
            )

    def test_zero_prefetch_budget_reduces_prediction_policy_to_demand_only(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="prefetch",
            cache_fraction=1.0,
            rho=0.5,
            prefetch_k=0,
        )
        result = simulator.run([self._request()])
        self.assertEqual(result.demand_transfers, 4)
        self.assertEqual(result.cache_hits, 0)

    def test_prediction_context_does_not_leak_across_requests(self):
        first = self._request()
        second = TraceRequest(
            "second",
            "second.json",
            "second.json",
            first.routes,
            first.prefill_tokens,
            first.decode_tokens,
        )
        predictions = {
            ("synthetic", 1, 0, 1): {1: (1.0,)},
            ("synthetic", 2, 0, 1): {1: (1.0,)},
        }
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="prefetch",
            cache_fraction=1.0,
            rho=0.5,
            predictor_name="transition",
            ahead=1,
            prefetch_k=1,
            prediction_events=predictions,
        )
        result = simulator.run([first, second])
        self.assertEqual(result.timely_hits, 2)
        self.assertEqual(simulator.contexts, {})

    def test_demand_overtakes_not_started_prefetch(self):
        request = TraceRequest(
            "priority",
            "priority.json",
            "priority.json",
            (((0,), (0,)), ((0,), (1,))),
            1,
            1,
        )
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="prefetch",
            cache_fraction=1.0,
            rho=1.0,
            predictor_name="transition",
            ahead=1,
            prefetch_k=1,
            prediction_events={("priority", 1, 0, 1): {1: (1.0,)}},
        )
        result = simulator.run([request])
        self.assertEqual(result.total_time, 3.0)
        self.assertEqual(result.demand_stall_time, 1.0)
        self.assertEqual(result.timely_hits, 1)

    def test_promoted_prefetch_does_not_overlap_queued_demand(self):
        request = TraceRequest(
            "promotion",
            "promotion.json",
            "promotion.json",
            (((0, 1), (0, 1)), ((0, 1), (0, 1))),
            1,
            1,
        )
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=3,
            top_k=2,
            policy="prefetch",
            cache_fraction=1.0,
            rho=2.0,
            predictor_name="transition",
            ahead=1,
            prefetch_k=2,
            prediction_events={
                ("promotion", 1, 0, 1): {2: (1.0,), 1: (0.9,)}
            },
        )
        result = simulator.run([request])
        self.assertEqual(result.total_time, 11.0)
        self.assertEqual(result.copy_engine_overlap_count, 0)
        transfers = sorted(
            simulator.transfers,
            key=lambda transfer: (transfer.engine_id, transfer.start_time, transfer.transfer_id),
        )
        for previous, current in zip(transfers, transfers[1:]):
            if previous.engine_id == current.engine_id:
                self.assertLessEqual(previous.ready_time, current.start_time)

    def test_h2d_accounting_excludes_prefetches_that_never_started(self):
        request = TraceRequest(
            "pending",
            "pending.json",
            "pending.json",
            (((0,), (0,)), ((0,), (0,))),
            1,
            1,
        )
        result = TraceSimulator(
            num_layers=2,
            num_experts=4,
            top_k=1,
            policy="prefetch",
            cache_fraction=1.0,
            rho=4.0,
            predictor_name="transition",
            ahead=1,
            prefetch_k=3,
            prediction_events={
                ("pending", 1, 0, 1): {1: (1.0,), 2: (0.9,), 3: (0.8,)}
            },
        ).run([request])
        self.assertEqual(result.scheduled_prefetch_transfers, 3)
        self.assertEqual(result.prefetch_transfers, 2)
        self.assertEqual(result.unstarted_prefetches_at_end, 1)
        self.assertEqual(result.useless_prefetch_transfers, 2)
        self.assertEqual(result.copy_engine_overlap_count, 0)

    def test_prefetch_byte_budget_is_strict_per_token_window(self):
        request = TraceRequest(
            "budget",
            "budget.json",
            "budget.json",
            (
                ((0,), (0,)),
                ((0,), (0,)),
                ((0,), (0,)),
                ((0,), (0,)),
            ),
            1,
            3,
        )
        predictions = {
            ("budget", 1, 0, 1): {1: (1.0,), 2: (0.9,)},
            ("budget", 2, 0, 1): {3: (1.0,), 4: (0.9,)},
            ("budget", 3, 0, 1): {3: (1.0,), 4: (0.9,)},
        }
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=5,
            top_k=1,
            policy="prefetch",
            cache_fraction=1.0,
            rho=0.1,
            predictor_name="transition",
            prefetch_k=2,
            expert_bytes=1,
            prefetch_budget_bytes_per_token=1,
            prefetch_budget_window_tokens=2,
            prediction_events=predictions,
        )
        result = simulator.run([request])
        summary = result.as_dict(expert_bytes=1)
        self.assertEqual(result.scheduled_prefetch_transfers, 3)
        self.assertEqual(result.prefetch_budget_bytes_allowed, 3)
        self.assertEqual(result.prefetch_budget_bytes_spent, 3)
        self.assertEqual(result.budget_rejected_prefetches, 3)
        self.assertEqual(
            simulator.prefetch_budget_spent_by_window,
            {("budget", 0): 2, ("budget", 1): 1},
        )
        self.assertLessEqual(
            summary["prefetch_h2d_bytes"], summary["prefetch_budget_bytes_spent"]
        )

    def test_two_copy_engines_parallelize_same_layer_demand(self):
        request = TraceRequest(
            "parallel",
            "parallel.json",
            "parallel.json",
            (((0, 1), (0, 1)), ((0, 1), (0, 1))),
            1,
            1,
        )
        one = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=2,
            policy="demand",
            cache_fraction=0.0,
            rho=1.0,
            copy_engines=1,
        ).run([request])
        two = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=2,
            policy="demand",
            cache_fraction=0.0,
            rho=1.0,
            copy_engines=2,
        ).run([request])
        self.assertEqual(one.total_time, 6.0)
        self.assertEqual(two.total_time, 4.0)

    def test_layer_policy_rejects_inconsistent_ahead(self):
        with self.assertRaises(ValueError):
            layer_policy_from_dict(
                {
                    "schema_version": "trace_ahead_layer_policy_v1",
                    "name": "bad",
                    "predictor": "transition",
                    "selection_split": "validation",
                    "layers": [
                        {
                            "target_layer": 2,
                            "source_layer": 0,
                            "ahead": 1,
                            "prefetch_k": 1,
                        }
                    ],
                },
                num_layers=3,
            )

    def test_layer_adaptive_confidence_controls_prefetch(self):
        request = TraceRequest(
            "adaptive",
            "adaptive.json",
            "adaptive.json",
            (((0,), (0,), (0,)), ((0,), (0,), (1,))),
            1,
            1,
        )
        predictions = {("adaptive", 1, 0, 2): {1: (0.4,)}}

        def table(threshold: float) -> LayerPolicyTable:
            return LayerPolicyTable(
                name="adaptive-test",
                predictor="transition",
                selection_split="validation",
                entries=(LayerPolicyEntry(2, 0, 1, threshold),),
            )

        rejected = TraceSimulator(
            num_layers=3,
            num_experts=2,
            top_k=1,
            policy="prefetch",
            cache_fraction=1.0,
            rho=0.5,
            predictor_name="transition",
            prediction_events=predictions,
            layer_policy=table(0.5),
        ).run([request])
        accepted = TraceSimulator(
            num_layers=3,
            num_experts=2,
            top_k=1,
            policy="prefetch",
            cache_fraction=1.0,
            rho=0.5,
            predictor_name="transition",
            prediction_events=predictions,
            layer_policy=table(0.3),
        ).run([request])

        self.assertEqual(rejected.ahead, "layer-adaptive")
        self.assertEqual(rejected.prediction_candidates, 1)
        self.assertEqual(rejected.confidence_rejected_prefetches, 1)
        self.assertEqual(rejected.prefetch_transfers, 0)
        self.assertEqual(accepted.confidence_rejected_prefetches, 0)
        self.assertEqual(accepted.prefetch_transfers, 1)
        self.assertEqual(accepted.timely_hits, 1)

    def test_prediction_loader_accepts_multiple_aheads(self):
        rows = [
            {
                "predictor": "transition",
                "ahead": ahead,
                "request_id": "r",
                "token_index": 1,
                "release_layer": 0,
                "target_layer": ahead,
                "predicted_experts": [ahead],
                "scores": [0.5],
            }
            for ahead in (1, 2, 4)
        ]
        loaded = load_prediction_events(rows, "transition", (1, 4))
        self.assertEqual(set(key[3] for key in loaded), {1, 4})

    def test_prediction_loader_keeps_only_layer_policy_source(self):
        rows = [
            {
                "predictor": "transition",
                "ahead": ahead,
                "request_id": "r",
                "token_index": 1,
                "release_layer": 4 - ahead,
                "target_layer": 4,
                "predicted_experts": [ahead],
                "scores": [0.5],
            }
            for ahead in (1, 2, 4)
        ]
        policy = LayerPolicyTable(
            name="selected-source",
            predictor="transition",
            selection_split="validation",
            entries=(LayerPolicyEntry(4, 2, 1, 0.0),),
        )
        loaded = load_prediction_events(
            rows, "transition", (1, 2, 4), layer_policy=policy
        )
        self.assertEqual(list(loaded), [("r", 1, 2, 4)])

    def test_hybrid_weights_are_explicit_and_validated(self):
        predictors = build_predictors(
            ["hybrid"],
            train_requests=[self._request()],
            num_layers=2,
            num_experts=2,
            ahead_values=(1,),
            hybrid_weights={
                "static": 0.0,
                "prefill": 0.0,
                "token_history": 1.0,
                "transition": 1.0,
            },
        )
        self.assertEqual(
            predictors["hybrid"].weights,
            {
                "static": 0.0,
                "prefill": 0.0,
                "token_history": 1.0,
                "transition": 1.0,
            },
        )
        with self.assertRaises(ValueError):
            build_predictors(
                ["hybrid"],
                train_requests=[self._request()],
                num_layers=2,
                num_experts=2,
                ahead_values=(1,),
                hybrid_weights={"transition": -1.0},
            )

    def test_deadline_scheduler_reorders_not_started_prefetch(self):
        simulator = TraceSimulator(
            num_layers=4,
            num_experts=2,
            top_k=1,
            policy="scheduler",
            cache_fraction=1.0,
            rho=1.0,
        )
        far_key = (3, 0)
        near_key = (1, 1)
        far = FutureUse(3, 0, 0.9, 3.0, 3.0, 0.9, "test", 3.0)
        near = FutureUse(1, 1, 0.8, 1.0, 1.0, 0.8, "test", 1.0)
        simulator.future[far_key] = far
        far_engine = simulator._deadline_engine(far_key, far)
        self.assertEqual(far_engine, 0)
        far_transfer = simulator._schedule(
            far_key,
            kind="prefetch",
            context=None,
            future=far,
            preferred_engine=far_engine,
        )
        simulator.future[near_key] = near
        near_engine = simulator._deadline_engine(near_key, near)
        self.assertEqual(near_engine, 0)
        near_transfer = simulator._schedule(
            near_key,
            kind="prefetch",
            context=None,
            future=near,
            preferred_engine=near_engine,
        )
        assert far_transfer is not None and near_transfer is not None
        self.assertEqual((near_transfer.start_time, near_transfer.ready_time), (0.0, 1.0))
        self.assertEqual((far_transfer.start_time, far_transfer.ready_time), (1.0, 2.0))

    def test_deadline_scheduler_rejects_infeasible_prefetch(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=1,
            top_k=1,
            policy="scheduler",
            cache_fraction=1.0,
            rho=1.0,
        )
        future = FutureUse(1, 0, 1.0, 0.5, 0.5, 1.0, "test", 0.5)
        self.assertIsNone(simulator._deadline_engine((1, 0), future))

    def test_transfer_value_gives_late_prefetch_partial_credit(self):
        future = FutureUse(1, 0, 0.5, 1.0, 1.0, 0.8, "test", 1.0)
        value = transfer_value(
            future,
            predicted_ready_time=1.5,
            demand_service_time=1.0,
            bandwidth_cost=0.1,
        )
        self.assertEqual(value.demand_ready_time, 2.0)
        self.assertEqual(value.stall_reduction, 0.5)
        self.assertEqual(value.expected_stall_reduction, 0.25)
        self.assertAlmostEqual(value.net_value, 0.15)

    def test_stall_scheduler_accepts_positive_late_prefetch(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=1,
            top_k=1,
            policy="stall_scheduler",
            cache_fraction=1.0,
            rho=1.0,
        )
        future = FutureUse(1, 0, 1.0, 0.5, 0.5, 1.0, "test", 0.5)
        choice = simulator._stall_engine((1, 0), future)
        self.assertIsNotNone(choice)
        assert choice is not None
        engine, value = choice
        self.assertEqual(engine, 0)
        self.assertGreater(value.predicted_ready_time, future.deadline)
        self.assertEqual(value.expected_stall_reduction, 0.5)

    def test_stall_scheduler_rejects_zero_value_prefetch(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=1,
            top_k=1,
            policy="stall_scheduler",
            cache_fraction=1.0,
            rho=1.0,
        )
        future = FutureUse(1, 0, 1.0, 0.0, 0.0, 1.0, "test", 0.0)
        self.assertIsNone(simulator._stall_engine((1, 0), future))

    def test_stall_scheduler_charges_queue_opportunity_cost(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=2,
            top_k=1,
            policy="stall_scheduler",
            cache_fraction=1.0,
            rho=1.0,
        )
        valuable = FutureUse(1, 0, 1.0, 0.5, 0.5, 1.0, "test", 0.5)
        simulator.future[(1, 0)] = valuable
        choice = simulator._stall_engine((1, 0), valuable)
        assert choice is not None
        transfer = simulator._schedule(
            (1, 0),
            kind="prefetch",
            context=None,
            future=valuable,
            preferred_engine=choice[0],
        )
        self.assertIsNotNone(transfer)
        displaced = FutureUse(1, 1, 0.4, 0.5, 0.5, 0.4, "test", 0.5)
        simulator.future[(1, 1)] = displaced
        self.assertIsNone(simulator._stall_engine((1, 1), displaced))

    def test_stall_scheduler_charges_eviction_opportunity_cost(self):
        simulator = TraceSimulator(
            num_layers=2,
            num_experts=1,
            top_k=1,
            policy="stall_scheduler",
            cache_fraction=0.5,
            rho=1.0,
            eviction_cost_weight=1.0,
        )
        resident = (0, 0)
        simulator.resident.add(resident)
        simulator.last_used[resident] = 0.0
        simulator.future[resident] = FutureUse(
            0, 0, 1.0, 2.0, 2.0, 1.0, "test", 2.0
        )
        candidate = FutureUse(1, 0, 0.5, 1.0, 1.0, 0.5, "test", 1.0)
        self.assertIsNone(simulator._stall_engine((1, 0), candidate))

    def test_future_aware_eviction_ignores_expired_prediction(self):
        expired = FutureUse(0, 0, 1.0, 1.0, 1.0, 1.0, "test", 1.0)
        active = FutureUse(0, 1, 0.1, 3.0, 3.0, 0.1, "test", 3.0)
        victim = choose_victim(
            {(0, 0), (0, 1)},
            {(0, 0): 2.0, (0, 1): 1.0},
            {(0, 0): expired, (0, 1): active},
            now=2.0,
            future_aware=True,
        )
        self.assertEqual(victim, (0, 0))


if __name__ == "__main__":
    unittest.main()
