import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

import duckdb
import numpy as np
import pandas as pd

import make_submission
import streamguard_ablation
import streamguard_benchmark
import streamguard_charts
import streamguard_cv
import streamguard_data
import streamguard_detect
import streamguard_evaluate
import streamguard_explain
import streamguard_features
import streamguard_forest
import streamguard_ingest
import streamguard_model
import streamguard_report
import streamguard_style
import streamguard_ui


class IngestionStateTests(unittest.TestCase):
    def test_cursor_round_trip_and_invalid_state_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            cursor_path = Path(temporary) / "state" / "cursor.json"
            cursor_path.parent.mkdir()
            streamguard_ingest.save_cursor(cursor_path, 123456)
            self.assertEqual(
                streamguard_ingest.load_cursor(cursor_path),
                (123456, "seq"),
            )
            streamguard_ingest.save_cursor(cursor_path, 789012)
            self.assertEqual(
                streamguard_ingest.load_cursor(cursor_path),
                (789012, "seq"),
            )

            cursor_path.write_text("{invalid", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "Invalid Jetstream cursor file"):
                streamguard_ingest.load_cursor(cursor_path)

    def test_legacy_cursor_is_loaded_as_time_us(self):
        with tempfile.TemporaryDirectory() as temporary:
            cursor_path = Path(temporary) / "cursor.json"
            cursor_path.write_text(
                json.dumps({"cursor": 1_798_000_000_000_000}),
                encoding="utf-8",
            )
            self.assertEqual(
                streamguard_ingest.load_cursor(cursor_path),
                (1_798_000_000_000_000, "time_us"),
            )

    def test_cursor_is_used_after_disconnect_without_resume_flag(self):
        self.assertIsNone(
            streamguard_ingest.cursor_for_connection(100, False, False)
        )
        self.assertEqual(
            streamguard_ingest.cursor_for_connection(100, False, True),
            100,
        )
        self.assertEqual(
            streamguard_ingest.cursor_for_connection(100, True, False),
            100,
        )

    def test_persistence_errors_stop_ingestion_instead_of_reconnecting(self):
        class FailingFile:
            def write(self, _):
                raise OSError("disk full")

        with patch("streamguard_ingest.save_cursor") as save_cursor:
            with self.assertRaisesRegex(RuntimeError, "ingestion stopped"):
                streamguard_ingest.persist_event(
                    FailingFile(),
                    io.StringIO(),
                    Path("cursor.json"),
                    {"payload": {}},
                    {"event_kind": "commit"},
                    123,
                )
        save_cursor.assert_not_called()

    def test_jetstream_v2_url_filters_commit_post_events(self):
        from urllib.parse import parse_qs, urlsplit

        url = streamguard_ingest.build_url(
            "jetstream.us-east.bsky.network",
            123456,
        )
        parsed = urlsplit(url)
        params = parse_qs(parsed.query)

        self.assertEqual(parsed.path, "/xrpc/network.bsky.jetstream.subscribeEvents")
        self.assertEqual(params["collections"], ["app.bsky.feed.post"])
        self.assertEqual(params["kinds"], ["commit"])
        self.assertEqual(params["cursor"], ["123456"])

    def test_v2_commit_envelope_normalizes_timestamp_and_sequence(self):
        envelope = {
            "payload": {
                "$type": "network.bsky.jetstream.subscribeEvents#commit",
                "did": "did:example:synthetic",
                "seq": 123456,
                "time": "2026-01-01T12:00:15.123456Z",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": "post-key",
                "record": {"text": "synthetic post", "facets": []},
            }
        }
        event, kind = streamguard_ingest.unpack_message(envelope)
        normalized = streamguard_ingest.normalize_event(
            event,
            "2026-01-01T12:00:16+00:00",
            event_kind=kind,
            raw_event=envelope,
        )

        self.assertEqual(normalized["event_kind"], "commit")
        self.assertEqual(normalized["cursor"], 123456)
        self.assertEqual(normalized["event_time"], "2026-01-01T12:00:15.123456+00:00")
        self.assertEqual(normalized["rkey"], "post-key")


class FeaturePipelineTests(unittest.TestCase):
    def test_feature_builder_aggregates_account_windows(self):
        events = [
            {
                "event_kind": "commit",
                "did": "did:example:synthetic",
                "event_time": "2026-01-01T12:00:15+00:00",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": "post-one",
                "cursor": 1001,
                "received_at": "2026-01-01T12:00:16+00:00",
                "link_count": 1,
                "text_length": 20,
            },
            {
                "event_kind": "commit",
                "did": "did:example:synthetic",
                "event_time": "2026-01-01T12:04:59+00:00",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": "post-two",
                "cursor": 1002,
                "received_at": "2026-01-01T12:00:17+00:00",
                "link_count": 2,
                "text_length": 40,
            },
            {
                "event_kind": "commit",
                "did": "did:example:synthetic",
                "event_time": "2026-01-01T12:03:00+00:00",
                "operation": "delete",
                "collection": "app.bsky.feed.post",
                "rkey": "post-three",
                "cursor": 1003,
                "received_at": "2026-01-01T12:00:18+00:00",
                "link_count": 0,
                "text_length": None,
            },
            {
                "event_kind": "commit",
                "did": "did:example:synthetic",
                "event_time": "2026-01-01T12:00:15+00:00",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": "post-one",
                "cursor": 1001,
                "received_at": "2026-01-01T12:00:19+00:00",
                "link_count": 1,
                "text_length": 20,
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            staging_dir = data_dir / "staging"
            staging_dir.mkdir()
            staged = staging_dir / "events_normalized.jsonl"
            staged.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )

            with patch("sys.argv", ["streamguard_features.py", "--data-dir", temporary]):
                with contextlib.redirect_stdout(io.StringIO()):
                    streamguard_features.main()

            result = pd.read_csv(
                data_dir / "features" / "account_activity_5min.csv"
            )
            self.assertEqual(len(result), 1)
            self.assertEqual(int(result.loc[0, "posts_created"]), 2)
            self.assertEqual(int(result.loc[0, "delete_count"]), 1)
            self.assertEqual(int(result.loc[0, "links_count"]), 3)
            self.assertEqual(float(result.loc[0, "avg_text_length"]), 30.0)
            self.assertEqual(float(result.loc[0, "posts_per_minute"]), 0.4)
            self.assertEqual(
                pd.Timestamp(result.loc[0, "window_start"]),
                pd.Timestamp("2026-01-01T12:00:00Z").tz_localize(None),
            )

    def test_feature_builder_emits_coherent_enriched_columns(self):
        events = [
            {
                "event_kind": "commit",
                "did": "did:example:enriched",
                "event_time": "2026-01-01T12:00:05+00:00",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": "p1",
                "cursor": 1,
                "received_at": "2026-01-01T12:00:06+00:00",
                "link_count": 1,
                "text_length": 17,
                "record_text": "#spam hello @alice",
                "language_tags": ["en"],
                "reply_parent": None,
                "links": ["https://a.example/x"],
            },
            {
                "event_kind": "commit",
                "did": "did:example:enriched",
                "event_time": "2026-01-01T12:01:05+00:00",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": "p2",
                "cursor": 2,
                "received_at": "2026-01-01T12:01:06+00:00",
                "link_count": 1,
                "text_length": 17,
                "record_text": "#spam hello @alice",
                "language_tags": ["en", "de"],
                "reply_parent": {"uri": "at://did:example:parent"},
                "links": ["https://b.example/y"],
            },
            {
                "event_kind": "commit",
                "did": "did:example:enriched",
                "event_time": "2026-01-01T12:02:05+00:00",
                "operation": "create",
                "collection": "app.bsky.feed.post",
                "rkey": "p3",
                "cursor": 3,
                "received_at": "2026-01-01T12:02:06+00:00",
                "link_count": 0,
                "text_length": 5,
                "record_text": "short",
                "language_tags": ["es"],
                "reply_parent": None,
                "links": [],
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            staging_dir = data_dir / "staging"
            staging_dir.mkdir()
            (staging_dir / "events_normalized.jsonl").write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            with patch("sys.argv", ["streamguard_features.py", "--data-dir", temporary]):
                with contextlib.redirect_stdout(io.StringIO()):
                    streamguard_features.main()
            row = pd.read_csv(
                data_dir / "features" / "account_activity_5min.csv"
            ).iloc[0]

        self.assertEqual(int(row["lang_count"]), 3)
        self.assertAlmostEqual(float(row["non_english_share"]), 0.3333, places=4)
        self.assertAlmostEqual(float(row["reply_share"]), 0.3333, places=4)
        self.assertEqual(int(row["hashtag_count"]), 2)
        self.assertEqual(int(row["mention_count"]), 2)
        self.assertEqual(float(row["text_length_max"]), 17.0)
        self.assertAlmostEqual(float(row["text_length_std"]), 6.93, places=2)
        self.assertAlmostEqual(
            float(row["duplicate_text_share"]), 0.6667, places=4
        )
        self.assertAlmostEqual(float(row["short_post_share"]), 1.0, places=4)
        self.assertAlmostEqual(float(row["link_density"]), 0.6667, places=4)
        self.assertEqual(int(row["unique_link_hosts"]), 2)

    def test_feature_builder_fails_on_malformed_jsonl(self):
        with tempfile.TemporaryDirectory() as temporary:
            staging_dir = Path(temporary) / "staging"
            staging_dir.mkdir()
            (staging_dir / "events_normalized.jsonl").write_text(
                '{"event_kind":"commit"}\n{malformed\n',
                encoding="utf-8",
            )

            with patch("sys.argv", ["streamguard_features.py", "--data-dir", temporary]):
                with self.assertRaises(duckdb.InvalidInputException):
                    streamguard_features.main()


class DetectionTests(unittest.TestCase):
    def test_rule_detector_assigns_severity_from_trigger_count(self):
        rules, severity = streamguard_detect.detect({
            "posts_created": "10",
            "delete_count": "3",
            "links_count": "0",
        })

        self.assertEqual(
            rules,
            ["HIGH_POST_VOLUME", "HIGH_DELETE_VOLUME"],
        )
        self.assertEqual(severity, "HIGH")

    def test_rule_detector_leaves_ordinary_window_unflagged(self):
        rules, severity = streamguard_detect.detect({
            "posts_created": "1",
            "delete_count": "0",
            "links_count": "0",
        })

        self.assertEqual(rules, [])
        self.assertEqual(severity, "NORMAL")

    def test_detector_export_does_not_include_account_identifier(self):
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary)
            features_dir = data_dir / "features"
            features_dir.mkdir()
            source = features_dir / "account_activity_5min.csv"
            with source.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(
                    output,
                    fieldnames=[
                        "did",
                        "window_start",
                        "posts_created",
                        "delete_count",
                        "links_count",
                        "avg_text_length",
                        "posts_per_minute",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "did": "did:example:private-marker",
                    "window_start": "2026-01-01T00:00:00+00:00",
                    "posts_created": 10,
                    "delete_count": 0,
                    "links_count": 0,
                    "avg_text_length": 30,
                    "posts_per_minute": 2,
                })

            with patch("sys.argv", ["streamguard_detect.py", "--data-dir", temporary]):
                streamguard_detect.main()

            alerts = (data_dir / "reports" / "anomaly_alerts.csv").read_text(
                encoding="utf-8"
            )
            self.assertNotIn("did:example:private-marker", alerts)
            self.assertNotIn("account_id", alerts)


class ModelTests(unittest.TestCase):
    def test_evaluation_reports_set_overlap_without_claiming_accuracy(self):
        result = streamguard_evaluate.compare_flags(
            [True, False, True],
            [True, True, False],
            contamination=0.02,
        )

        self.assertEqual(result["overlap_candidates"], 1)
        self.assertEqual(result["rules_only"], 1)
        self.assertEqual(result["model_only"], 1)
        self.assertAlmostEqual(result["jaccard_overlap"], 1 / 3, places=4)

    def test_evaluation_rejects_mismatched_flag_arrays(self):
        with self.assertRaisesRegex(ValueError, "same number of rows"):
            streamguard_evaluate.compare_flags([True], [False, True], 0.02)

    def test_isolation_forest_is_repeatable_and_excludes_identifiers(self):
        features = pd.DataFrame({
            "did": [f"did:example:{index}" for index in range(30)],
            "window_start": pd.date_range("2026-01-01", periods=30, freq="5min", tz="UTC"),
            "posts_created": [1 + index % 3 for index in range(30)],
            "delete_count": [index % 2 for index in range(30)],
            "links_count": [index % 3 for index in range(30)],
            "avg_text_length": [
                40 + index if index != 2 else None for index in range(30)
            ],
            "posts_per_minute": [0.2 + (index % 3) / 5 for index in range(30)],
        })

        first = streamguard_model.score_features(features, contamination=0.1)
        second = streamguard_model.score_features(features, contamination=0.1)

        self.assertNotIn("did", first.columns)
        self.assertNotIn("posts_per_minute", first.columns)
        self.assertEqual(first["anomaly_score"].tolist(), second["anomaly_score"].tolist())
        self.assertEqual(first["is_anomaly"].tolist(), second["is_anomaly"].tolist())
        self.assertTrue(first["anomaly_score"].notna().all())
        self.assertGreater(int(first["is_anomaly"].sum()), 0)

    def test_isolation_forest_rejects_too_few_rows(self):
        features = pd.DataFrame(columns=["window_start", *streamguard_model.MODEL_FEATURES])
        with self.assertRaisesRegex(ValueError, "At least 10"):
            streamguard_model.score_features(features)

    def test_feature_sets_resolve_and_reject_unknown_names(self):
        self.assertEqual(
            streamguard_model.model_features("base"),
            streamguard_model.BASE_FEATURES,
        )
        self.assertEqual(
            streamguard_model.model_features(),
            streamguard_model.BASE_FEATURES,
        )
        self.assertEqual(set(streamguard_model.FEATURE_SETS), {"base", "enriched"})
        with self.assertRaisesRegex(ValueError, "Unknown feature set"):
            streamguard_model.model_features("missing")


class CrossValidationTests(unittest.TestCase):
    @staticmethod
    def _features(block_sizes, start="2026-10-28 10:00"):
        rows = []
        for offset, size in enumerate(block_sizes):
            block = pd.Timestamp(start, tz="UTC") + pd.Timedelta(hours=offset)
            for index in range(size):
                rows.append(
                    {
                        "did": f"did:example:{offset}-{index}",
                        "window_start": block
                        + pd.Timedelta(minutes=5 * (index % 12)),
                        "posts_created": float(index % 7),
                        "delete_count": float(index % 3),
                        "links_count": float(index % 4),
                        "avg_text_length": 20.0 + (index % 5),
                    }
                )
        return pd.DataFrame(rows)

    def test_rolling_origin_folds_are_time_ordered_and_disjoint(self):
        features = self._features([20, 20, 20, 20, 20])
        folds = streamguard_cv.rolling_origin_folds(
            features, min_train_rows=1, min_eval_rows=1
        )
        self.assertEqual(len(folds), 3)
        blocks = sorted(
            pd.to_datetime(features["window_start"], utc=True)
            .dt.floor("1h")
            .unique()
        )
        for index, fold in enumerate(folds):
            self.assertEqual(list(fold["train_blocks"]), list(blocks[: index + 1]))
            self.assertEqual(fold["validation_block"], blocks[index + 1])
            self.assertEqual(fold["test_block"], blocks[index + 2])
            self.assertFalse(set(fold["train_blocks"]) & {fold["validation_block"]})
            self.assertFalse({fold["validation_block"]} & {fold["test_block"]})

    def test_rolling_origin_skips_small_training_blocks(self):
        features = self._features([5, 200, 200, 200, 200])
        folds = streamguard_cv.rolling_origin_folds(
            features, min_train_rows=100, min_eval_rows=10
        )
        self.assertEqual(len(folds), 2)
        blocks = sorted(
            pd.to_datetime(features["window_start"], utc=True)
            .dt.floor("1h")
            .unique()
        )
        self.assertEqual(folds[0]["validation_block"], blocks[2])
        self.assertEqual(folds[0]["test_block"], blocks[3])
        self.assertEqual(folds[-1]["test_block"], blocks[-1])

    def test_select_folds_evenly_spaced_and_includes_last(self):
        folds = [{"fold": index} for index in range(10)]
        selected = streamguard_cv.select_folds(folds, max_folds=4)
        self.assertEqual(len(selected), 4)
        self.assertIs(selected[-1], folds[-1])
        indices = [fold["fold"] for fold in selected]
        self.assertEqual(indices, sorted(set(indices)))
        self.assertEqual(streamguard_cv.select_folds(folds, None), folds)

    def test_summarize_reports_mean_and_std(self):
        folds = [
            {
                "isolation_forest": {"pr_auc": 0.5, "f1": 0.4},
                "robust_z": {"pr_auc": 0.4, "f1": 0.3},
                "rules": {"f1": 0.2},
            },
            {
                "isolation_forest": {"pr_auc": 0.7, "f1": 0.6},
                "robust_z": {"pr_auc": 0.6, "f1": 0.5},
                "rules": {"f1": 0.4},
            },
        ]
        summary = streamguard_cv.summarize(folds)
        self.assertAlmostEqual(summary["isolation_forest"]["f1"]["mean"], 0.5)
        self.assertAlmostEqual(summary["isolation_forest"]["f1"]["std"], 0.1)
        self.assertEqual(summary["isolation_forest"]["f1"]["n"], 2)
        self.assertNotIn("pr_auc", summary["rules"])

    def test_evaluate_fold_is_deterministic_and_identifier_free(self):
        features = self._features([200, 200, 200])
        folds = streamguard_cv.rolling_origin_folds(
            features, min_train_rows=1, min_eval_rows=1
        )
        first = streamguard_cv.evaluate_fold(
            features, folds[0], anomaly_fraction=0.05, seed=7
        )
        second = streamguard_cv.evaluate_fold(
            features, folds[0], anomaly_fraction=0.05, seed=7
        )
        self.assertEqual(first["isolation_forest"], second["isolation_forest"])
        self.assertEqual(first["robust_z"], second["robust_z"])
        self.assertEqual(first["rules"], second["rules"])
        self.assertEqual(first["test_injected"], second["test_injected"])
        self.assertNotIn("did", json.dumps(first))

    def test_plot_cv_writes_figure(self):
        folds = [
            {
                "isolation_forest": {"pr_auc": 0.8, "f1": 0.7},
                "robust_z": {"pr_auc": 0.7, "f1": 0.6},
                "rules": {"f1": 0.5},
            },
            {
                "isolation_forest": {"pr_auc": 0.82, "f1": 0.72},
                "robust_z": {"pr_auc": 0.72, "f1": 0.62},
                "rules": {"f1": 0.52},
            },
        ]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary) / "cv.png"
            streamguard_cv.plot_cv(folds, output)
            self.assertTrue(output.is_file())
            self.assertGreater(output.stat().st_size, 0)


class SplitGuardTests(unittest.TestCase):
    @staticmethod
    def _blocks(counts):
        start = pd.Timestamp("2026-12-13 08:00", tz="UTC")
        rows = []
        for offset, size in enumerate(counts):
            for index in range(size):
                rows.append(
                    {
                        "window_start": start
                        + pd.Timedelta(hours=offset, minutes=5 * (index % 12))
                    }
                )
        return pd.DataFrame(rows)

    def test_partial_final_block_cannot_become_test(self):
        features = self._blocks([100, 100, 100, 5])
        train, validation, test = streamguard_benchmark.split_three_way(features)
        self.assertEqual(validation["window_start"].dt.hour.unique().tolist(), [9])
        self.assertEqual(test["window_start"].dt.hour.unique().tolist(), [10])
        self.assertTrue((train["window_start"].dt.hour == 8).all())

    def test_split_rejects_too_few_usable_blocks(self):
        features = self._blocks([2, 2, 2, 2])
        with self.assertRaises(ValueError):
            streamguard_benchmark.split_three_way(features)


def _tiny_features(rows_per_block=80, blocks=4):
    """Small four-block feature table shared by the explain/forest tests."""
    start = pd.Timestamp("2026-10-28 10:00", tz="UTC")
    rows = []
    for block in range(blocks):
        for index in range(rows_per_block):
            rows.append(
                {
                    "did": f"did:example:{block}-{index}",
                    "window_start": start
                    + pd.Timedelta(hours=block, minutes=5 * (index % 12)),
                    "posts_created": float(index % 20),
                    "delete_count": float(index % 4),
                    "links_count": float((index * 3) % 15),
                    "avg_text_length": 20.0 + (index % 40),
                }
            )
    return pd.DataFrame(rows)


class ExplainabilityTests(unittest.TestCase):
    def setUp(self):
        self.features = list(streamguard_model.model_features("base"))
        self.train = _tiny_features()
        self.model = streamguard_benchmark.fit_model(
            self.train, 0.1, n_estimators=12, max_samples=96
        )
        test = self.train.iloc[-80:].copy()
        self.benchmark, _ = streamguard_benchmark.inject_anomalies(
            test, 8, np.random.default_rng(0)
        )
        self.labels = self.benchmark["label"].to_numpy(dtype=int)

    def test_permutation_importance_ranks_and_is_deterministic(self):
        first = streamguard_explain.permutation_importance(
            self.model,
            self.benchmark,
            self.labels,
            self.features,
            repeats=2,
            seed=0,
        )
        second = streamguard_explain.permutation_importance(
            self.model,
            self.benchmark,
            self.labels,
            self.features,
            repeats=2,
            seed=0,
        )
        self.assertEqual(first, second)
        drops = [row["mean_drop"] for row in first["features"]]
        self.assertEqual(drops, sorted(drops, reverse=True))
        self.assertGreaterEqual(first["baseline_pr_auc"], 0.0)
        self.assertLessEqual(first["baseline_pr_auc"], 1.0)
        self.assertEqual(
            {row["feature"] for row in first["features"]}, set(self.features)
        )

    def test_split_importance_shares_sum_to_one(self):
        rows = streamguard_explain.split_importance(self.model, self.features)
        self.assertEqual({row["feature"] for row in rows}, set(self.features))
        self.assertAlmostEqual(sum(row["share"] for row in rows), 1.0, places=3)
        self.assertAlmostEqual(
            sum(row["depth_weighted_share"] for row in rows), 1.0, places=3
        )

    def test_isolation_depths_and_local_records_are_anonymous(self):
        imputer, estimator = streamguard_explain._parts(self.model)
        imputed = imputer.transform(
            self.benchmark[self.features].apply(pd.to_numeric, errors="coerce")
        )
        depths, isolating = streamguard_explain.isolation_depths(
            estimator, imputed, tree_limit=4
        )
        self.assertEqual(depths.shape, (len(imputed),))
        self.assertTrue((depths > 0).all())
        self.assertEqual(isolating.shape, imputed.shape)

        scores = -estimator.decision_function(imputed)
        records = streamguard_explain.local_explanations(
            self.benchmark,
            scores,
            self.model,
            self.train,
            feature_set="base",
            threshold=0.0,
            limit=10,
            depth_sample=50,
            seed=0,
        )
        self.assertTrue(records)
        expected = {
            "window_start",
            "anomaly_score",
            "is_flagged",
            "label",
            "pattern",
            "isolation_depth_mean",
            "depth_percentile",
            "isolating_feature",
            "top_deviating_feature",
            "top_deviation_z",
        }
        self.assertTrue(expected <= set(records[0]))
        serialized = json.dumps(records)
        self.assertNotIn('"did"', serialized)
        self.assertNotIn("did:plc:", serialized)

    def test_hyperparameter_sweep_covers_each_parameter_and_defaults(self):
        rows = streamguard_explain.hyperparameter_sweep(
            self.train,
            self.benchmark,
            self.labels,
            feature_set="base",
            seed=0,
            contamination=0.1,
            n_estimators_options=(200, 20),
            sample_options=(32, 10_000_000),
            contamination_options=(0.05, 0.1),
        )
        self.assertEqual(
            {row["parameter"] for row in rows},
            {"n_estimators", "max_samples", "contamination"},
        )
        self.assertEqual(len([row for row in rows if row.get("default")]), 3)
        samples = {
            row["max_samples"]
            for row in rows
            if row["parameter"] == "max_samples"
        }
        self.assertEqual(samples, {"auto", 32})


class ForestViewTests(unittest.TestCase):
    def setUp(self):
        self.features = list(streamguard_model.model_features("base"))
        self.train = _tiny_features()
        self.model = streamguard_benchmark.fit_model(
            self.train, 0.1, n_estimators=8, max_samples=64
        )
        imputer, self.estimator = streamguard_forest._parts(self.model)
        test = self.train.iloc[-80:].copy()
        self.benchmark, _ = streamguard_benchmark.inject_anomalies(
            test, 8, np.random.default_rng(1)
        )
        self.imputed = imputer.transform(
            self.benchmark[self.features].apply(pd.to_numeric, errors="coerce")
        )

    def test_export_tree_respects_depth_and_links_children(self):
        tree = streamguard_forest.export_tree(
            self.estimator, self.features, max_depth=2
        )
        nodes = tree["nodes"]
        self.assertEqual(nodes[0]["id"], 0)
        self.assertIsNone(nodes[0]["parent"])
        self.assertTrue(all(node["depth"] <= 2 for node in nodes))
        by_id = {node["id"]: node for node in nodes}
        for node in nodes:
            if node["depth"] == 2:
                self.assertTrue(node["leaf"] or node["truncated"])
            for child in (node["left"], node["right"]):
                if child is not None:
                    self.assertIn(child, by_id)
                    self.assertEqual(by_id[child]["parent"], node["id"])

    def test_score_surface_covers_injected_range_and_matches_threshold(self):
        surface = streamguard_forest.score_surface(
            self.model,
            self.train,
            self.benchmark,
            feature_set="base",
            x_feature="posts_created",
            y_feature="links_count",
            grid_size=7,
            threshold=0.0,
        )
        again = streamguard_forest.score_surface(
            self.model,
            self.train,
            self.benchmark,
            feature_set="base",
            x_feature="posts_created",
            y_feature="links_count",
            grid_size=7,
            threshold=0.0,
        )
        self.assertEqual(surface["scores"].shape, (7, 7))
        self.assertTrue(np.allclose(surface["scores"], again["scores"]))
        planted = self.benchmark.loc[
            self.benchmark["label"] == 1, "posts_created"
        ].max()
        self.assertGreaterEqual(surface["x"][-1], planted)

        rows = streamguard_forest.surface_rows(surface, 0.0)
        self.assertEqual(len(rows), 49)
        for row in rows:
            self.assertEqual(
                row["above_threshold"], row["anomaly_score"] >= 0.0
            )

    def test_representative_paths_cover_patterns_and_match_depth(self):
        scores = -self.estimator.decision_function(self.imputed)
        meta = streamguard_forest.representative_rows(self.benchmark, scores)
        self.assertTrue(meta)
        picked = self.imputed[[item["row_index"] for item in meta]]
        paths = streamguard_forest.isolation_paths(
            self.estimator, picked, meta, self.features
        )
        self.assertEqual(len(paths), len(meta))
        self.assertEqual(len({path["pattern"] for path in paths}), len(paths))
        for path in paths:
            self.assertEqual(len(path["steps"]), path["path_depth"])
            for depth, step in enumerate(path["steps"]):
                self.assertEqual(step["depth"], depth)
                self.assertIn(step["direction"], {"left", "right"})

    def test_figures_write_without_identifiers(self):
        tree = streamguard_forest.export_tree(
            self.estimator, self.features, max_depth=2
        )
        surface = streamguard_forest.score_surface(
            self.model,
            self.train,
            self.benchmark,
            feature_set="base",
            x_feature="posts_created",
            y_feature="links_count",
            grid_size=6,
            threshold=0.0,
        )
        scores = -self.estimator.decision_function(self.imputed)
        meta = streamguard_forest.representative_rows(self.benchmark, scores)
        paths = streamguard_forest.isolation_paths(
            self.estimator,
            self.imputed[[item["row_index"] for item in meta]],
            meta,
            self.features,
        )
        with tempfile.TemporaryDirectory() as temporary:
            outputs = [
                Path(temporary) / "surface.png",
                Path(temporary) / "paths.png",
                Path(temporary) / "tree.png",
            ]
            streamguard_forest.plot_surface(
                surface,
                self.benchmark,
                self.model,
                outputs[0],
                feature_set="base",
                threshold=0.0,
            )
            streamguard_forest.plot_paths(paths, outputs[1])
            streamguard_forest.plot_tree(tree, outputs[2])
            for output in outputs:
                self.assertTrue(output.is_file())
                self.assertGreater(output.stat().st_size, 0)
        self.assertNotIn("did:plc:", json.dumps(paths))


class EnrichmentTests(unittest.TestCase):
    def test_enriched_pattern_values_are_coherent(self):
        enriched = set(streamguard_model.ENRICHED_FEATURES) - set(
            streamguard_model.BASE_FEATURES
        )
        rng = np.random.default_rng(0)
        share_keys = (
            "non_english_share",
            "reply_share",
            "duplicate_text_share",
            "short_post_share",
        )
        for pattern in streamguard_benchmark.PATTERNS:
            values = streamguard_benchmark.enriched_pattern_values(
                pattern, 10, 6, 80.0, rng
            )
            self.assertEqual(set(values), enriched)
            self.assertAlmostEqual(values["link_density"], 0.6, places=4)
            self.assertLessEqual(values["unique_link_hosts"], 6)
            self.assertGreaterEqual(values["unique_link_hosts"], 0)
            self.assertGreaterEqual(values["text_length_max"], 80.0)
            for key in share_keys:
                self.assertGreaterEqual(values[key], 0.0, key)
                self.assertLessEqual(values[key], 1.0, key)

    def test_anomaly_row_includes_every_enriched_feature(self):
        row = streamguard_benchmark.make_anomaly_row(
            "LINK_FARM",
            pd.Timestamp("2026-01-01T12:00:00Z"),
            0,
            np.random.default_rng(0),
        )
        for feature in streamguard_model.ENRICHED_FEATURES:
            self.assertIn(feature, row)
            self.assertIsNotNone(row[feature])
        self.assertAlmostEqual(
            row["link_density"],
            round(row["links_count"] / row["posts_created"], 4),
            places=4,
        )


class AblationDecisionTests(unittest.TestCase):
    @staticmethod
    def _validation(pr_auc, ci):
        return {"pr_auc": pr_auc, "pr_auc_95ci": ci}

    @staticmethod
    def _recalls(value=0.8):
        return {
            pattern: {"recall": value}
            for pattern in streamguard_benchmark.PATTERNS
        }

    def test_promotes_when_every_condition_holds(self):
        decision = streamguard_ablation.decide_promotion(
            self._validation(0.70, [0.62, 0.70]),
            self._validation(0.75, [0.71, 0.80]),
            self._recalls(0.8),
            self._recalls(0.8),
        )
        self.assertTrue(decision["promote_enriched"])
        self.assertAlmostEqual(decision["delta_pr_auc"], 0.05)
        self.assertTrue(decision["ci_separated"])

    def test_keeps_base_when_intervals_overlap(self):
        decision = streamguard_ablation.decide_promotion(
            self._validation(0.70, [0.62, 0.74]),
            self._validation(0.75, [0.71, 0.80]),
            self._recalls(0.8),
            self._recalls(0.8),
        )
        self.assertFalse(decision["promote_enriched"])
        self.assertFalse(decision["ci_separated"])

    def test_keeps_base_when_pattern_recall_drops(self):
        enriched = self._recalls(0.8)
        enriched["LINK_FARM"] = {"recall": 0.7}
        decision = streamguard_ablation.decide_promotion(
            self._validation(0.70, [0.62, 0.70]),
            self._validation(0.75, [0.71, 0.80]),
            self._recalls(0.8),
            enriched,
        )
        self.assertFalse(decision["promote_enriched"])
        self.assertAlmostEqual(decision["max_pattern_recall_drop"], 0.1)

    def test_keeps_base_when_improvement_is_small(self):
        decision = streamguard_ablation.decide_promotion(
            self._validation(0.70, [0.62, 0.70]),
            self._validation(0.705, [0.67, 0.75]),
            self._recalls(0.8),
            self._recalls(0.8),
        )
        self.assertFalse(decision["promote_enriched"])
        self.assertFalse(decision["improvement_met"])

    def test_missing_pattern_recall_is_ignored(self):
        enriched = self._recalls(0.8)
        enriched["BURST_SPAM"] = {"recall": None}
        decision = streamguard_ablation.decide_promotion(
            self._validation(0.70, [0.62, 0.70]),
            self._validation(0.75, [0.71, 0.80]),
            self._recalls(0.8),
            enriched,
        )
        self.assertTrue(decision["promote_enriched"])
        self.assertNotIn("BURST_SPAM", decision["pattern_recall_drops"])


class ExplainContextTests(unittest.TestCase):
    def test_load_context_reads_optional_explain_artifacts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            reports = root / "reports"
            reports.mkdir()
            (reports / "evaluation_cv.json").write_text(
                json.dumps({"folds": []}), encoding="utf-8"
            )
            (reports / "explain_global.json").write_text(
                json.dumps({"config": {"feature_set": "base"}}), encoding="utf-8"
            )
            (reports / "forest_tree.json").write_text(
                json.dumps({"paths": []}), encoding="utf-8"
            )
            (reports / "explain_local.csv").write_text(
                "window_start,anomaly_score,is_flagged,label,pattern,"
                "isolation_depth_mean,depth_percentile,isolating_feature,"
                "top_deviating_feature,top_deviation_z\n"
                "2026-10-28T19:15:00+00:00,0.12,True,1,BURST_SPAM,"
                "2.0,0.99,links_count,posts_created,4.5\n",
                encoding="utf-8",
            )
            context = streamguard_data.load_context(root)
            self.assertTrue(context.has_cv)
            self.assertTrue(context.has_explain)
            self.assertTrue(context.has_forest)
            self.assertEqual(len(context.explain_local), 1)
            self.assertTrue(
                pd.api.types.is_datetime64_any_dtype(
                    context.explain_local["window_start"]
                )
            )

    def test_load_context_without_explain_artifacts_stays_empty(self):
        with tempfile.TemporaryDirectory() as temporary:
            context = streamguard_data.load_context(Path(temporary))
            self.assertFalse(context.has_cv)
            self.assertFalse(context.has_explain)
            self.assertFalse(context.has_forest)
            self.assertTrue(context.explain_local.empty)


class ReportPrivacyTests(unittest.TestCase):
    def test_report_contains_aggregate_counts_only(self):
        private_id = "did:example:private-marker"
        private_text = "private post text marker"
        with tempfile.TemporaryDirectory() as temporary:
            staging_dir = Path(temporary) / "staging"
            staging_dir.mkdir()
            staged = staging_dir / "events_normalized.jsonl"
            events = [
                {
                    "event_kind": "commit",
                    "did": private_id,
                    "event_time": "2026-01-01T00:00:00+00:00",
                    "operation": "create",
                    "collection": "app.bsky.feed.post",
                    "rkey": "synthetic-record",
                    "cursor": 123456,
                    "at_uri": "at://example/post/1",
                    "record_text": private_text,
                    "text_length": len(private_text),
                    "link_count": 0,
                }
            ]
            staged.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )

            output = io.StringIO()
            with patch("sys.argv", ["streamguard_report.py", "--data-dir", temporary]):
                with contextlib.redirect_stdout(output):
                    streamguard_report.main()

            summary_path = Path(temporary) / "reports" / "staging_summary.json"
            result = output.getvalue() + summary_path.read_text(encoding="utf-8")
            self.assertNotIn(private_id, result)
            self.assertNotIn(private_text, result)
            self.assertIn('"normalized_events": 1', result)

    def test_report_fails_on_malformed_jsonl(self):
        with tempfile.TemporaryDirectory() as temporary:
            staging_dir = Path(temporary) / "staging"
            staging_dir.mkdir()
            (staging_dir / "events_normalized.jsonl").write_text(
                '{"event_kind":"commit"}\n{malformed\n',
                encoding="utf-8",
            )

            with patch("sys.argv", ["streamguard_report.py", "--data-dir", temporary]):
                with self.assertRaises(duckdb.InvalidInputException):
                    streamguard_report.main()


class DataLayerTests(unittest.TestCase):
    @staticmethod
    def _frame():
        return pd.DataFrame(
            {
                "window_start": pd.to_datetime(
                    [
                        "2026-10-28T10:00:00Z",
                        "2026-10-28T10:05:00Z",
                        "2026-10-28T14:00:00Z",
                        "2026-10-28T18:35:00Z",
                    ],
                    utc=True,
                ),
                "value": [1, 2, 3, 4],
            }
        )

    def test_hour_blocks_are_unique_sorted_and_labelled(self):
        blocks = streamguard_data.hour_blocks(self._frame())
        self.assertEqual([block.hour for block in blocks], [10, 14, 18])
        self.assertEqual(streamguard_data.block_label(blocks[1]), "14:00")
        self.assertEqual(streamguard_data.hour_blocks(pd.DataFrame()), [])

    def test_block_labels_are_unique_across_days(self):
        blocks = [
            pd.Timestamp("2026-10-28T15:00:00Z"),
            pd.Timestamp("2026-12-13T15:00:00Z"),
            pd.Timestamp("2026-12-14T09:00:00Z"),
        ]
        labels = streamguard_data.block_labels(blocks)
        self.assertEqual(labels, ["28 Oct 15:00", "13 Dec 15:00", "14 Dec 09:00"])
        self.assertEqual(len(set(labels)), len(labels))
        self.assertEqual(streamguard_data.block_labels(blocks[:1]), ["15:00"])
        self.assertEqual(streamguard_data.block_labels([]), [])

    def test_filter_by_blocks_keeps_only_selected_hours(self):
        frame = self._frame()
        blocks = streamguard_data.hour_blocks(frame)
        filtered = streamguard_data.filter_by_blocks(frame, blocks[:1])
        self.assertEqual(len(filtered), 2)
        self.assertTrue((filtered["window_start"].dt.hour == 10).all())
        self.assertTrue(streamguard_data.filter_by_blocks(frame, []).empty)
        self.assertTrue(streamguard_data.filter_by_blocks(pd.DataFrame(), blocks).empty)

    def test_severity_helpers_order_and_filter_case_insensitively(self):
        alerts = pd.DataFrame(
            {"severity": ["low", "HIGH", "medium", "HIGH", None]}
        )
        self.assertEqual(
            streamguard_data.severity_levels(alerts), ["HIGH", "MEDIUM", "LOW"]
        )
        filtered = streamguard_data.filter_by_severity(alerts, ["high"])
        self.assertEqual(len(filtered), 2)
        self.assertTrue((filtered["severity"] == "HIGH").all())
        self.assertTrue(streamguard_data.filter_by_severity(alerts, []).empty)
        self.assertEqual(streamguard_data.severity_levels(pd.DataFrame()), [])

    def test_model_alignment_requires_same_windows_in_order(self):
        features = self._frame()
        aligned = features[["window_start"]].copy()
        self.assertTrue(streamguard_data.model_matches_features(features, aligned))
        reordered = aligned.iloc[::-1].reset_index(drop=True)
        self.assertFalse(streamguard_data.model_matches_features(features, reordered))
        self.assertFalse(
            streamguard_data.model_matches_features(features, aligned.iloc[:2])
        )
        self.assertFalse(
            streamguard_data.model_matches_features(features, pd.DataFrame())
        )

    def test_flag_mask_interprets_csv_booleans(self):
        mask = streamguard_data.flag_mask(pd.Series(["true", "False", "TRUE", "0"]))
        self.assertEqual(mask.tolist(), [True, False, True, False])
        self.assertTrue(streamguard_data.flag_mask(pd.Series(dtype=object)).empty)

    def test_split_rules_handles_separators_and_missing_values(self):
        self.assertEqual(
            streamguard_data.split_rules("HIGH_POST_VOLUME;HIGH_LINK_VOLUME"),
            ["HIGH_POST_VOLUME", "HIGH_LINK_VOLUME"],
        )
        self.assertEqual(
            streamguard_data.split_rules("A|B,C"), ["A", "B", "C"]
        )
        for empty in (None, "", "nan", "None", float("nan")):
            self.assertEqual(streamguard_data.split_rules(empty), [])

    def test_rule_trigger_counts_use_candidate_windows_as_denominator(self):
        alerts = pd.DataFrame(
            {
                "triggered_rules": [
                    "HIGH_POST_VOLUME;HIGH_LINK_VOLUME",
                    "HIGH_DELETE_VOLUME",
                    "HIGH_POST_VOLUME",
                ]
            }
        )
        frame = streamguard_data.rule_trigger_counts(alerts)
        self.assertEqual(
            frame["Code"].tolist(),
            ["HIGH_POST_VOLUME", "HIGH_LINK_VOLUME", "HIGH_DELETE_VOLUME"],
        )
        self.assertEqual(
            frame["Rule"].tolist(),
            ["Post volume", "Link volume", "Delete volume"],
        )
        self.assertEqual(frame["Count"].tolist(), [2, 1, 1])
        self.assertAlmostEqual(frame.loc[0, "Share"], 2 / 3)
        self.assertTrue(streamguard_data.rule_trigger_counts(pd.DataFrame()).empty)
        self.assertTrue(
            streamguard_data.rule_trigger_counts(
                pd.DataFrame({"triggered_rules": ["", None]})
            ).empty
        )

    def test_rule_combination_counts_canonicalizes_and_assigns_severity(self):
        alerts = pd.DataFrame(
            {
                "triggered_rules": [
                    "HIGH_LINK_VOLUME;HIGH_POST_VOLUME",
                    "HIGH_POST_VOLUME;HIGH_LINK_VOLUME",
                    "HIGH_DELETE_VOLUME",
                    "",
                    None,
                ]
            }
        )
        frame = streamguard_data.rule_combination_counts(alerts)
        self.assertEqual(len(frame), 2)
        top = frame.iloc[0]
        self.assertEqual(top["Combination"], "Post + Link")
        self.assertEqual(top["Rules"], "HIGH_POST_VOLUME;HIGH_LINK_VOLUME")
        self.assertEqual(top["Severity"], "HIGH")
        self.assertEqual(top["Count"], 2)
        self.assertAlmostEqual(top["Share"], 2 / 3)
        single = frame[frame["Combination"] == "Delete"].iloc[0]
        self.assertEqual(single["Severity"], "MEDIUM")
        self.assertAlmostEqual(single["Share"], 1 / 3)

    def _context(self):
        features = pd.DataFrame(
            {
                "window_start": pd.to_datetime(
                    [
                        "2026-10-28T10:00:00Z",
                        "2026-10-28T10:05:00Z",
                        "2026-10-28T14:00:00Z",
                    ],
                    utc=True,
                ),
                "posts_created": [1, 2, 3],
            }
        )
        alerts = pd.DataFrame(
            {
                "window_start": pd.to_datetime(
                    ["2026-10-28T10:00:00Z", "2026-10-28T14:00:00Z"], utc=True
                ),
                "severity": ["HIGH", "MEDIUM"],
                "triggered_rules": ["A", "B"],
            }
        )
        model_scores = pd.DataFrame(
            {
                "window_start": features["window_start"],
                "is_rule_alert": [True, False, True],
                "is_anomaly": [True, False, True],
            }
        )
        return streamguard_data.AppContext(
            data_dir=Path("data"),
            features=features,
            alerts=alerts,
            model_scores=model_scores,
            evaluation={},
            benchmark={},
            missing=(),
            model_aligned=True,
        )

    def test_select_exposes_consistent_overlap_counts(self):
        context = self._context()
        blocks = streamguard_data.hour_blocks(context.features)
        selection = streamguard_data.select(context, blocks, ["HIGH", "MEDIUM"])

        self.assertEqual(selection.rule_count, 2)
        self.assertEqual(selection.model_count, 2)
        self.assertEqual(selection.both_count, 2)
        self.assertEqual(selection.rules_only_count, 0)
        self.assertEqual(selection.model_only_count, 0)
        self.assertEqual(selection.union_count, 2)
        self.assertAlmostEqual(selection.jaccard, 1.0)
        self.assertFalse(selection.severity_filtered)
        self.assertTrue(selection.has_overlap_data)

    def test_severity_filters_rules_but_not_model_overlap(self):
        context = self._context()
        blocks = streamguard_data.hour_blocks(context.features)
        selection = streamguard_data.select(context, blocks, ["HIGH"])

        self.assertEqual(selection.rule_count, 1)
        self.assertTrue(selection.severity_filtered)
        self.assertEqual(selection.model_count, 2)
        self.assertEqual(selection.both_count, 2)

    def test_select_limits_every_frame_to_selected_blocks(self):
        context = self._context()
        morning = streamguard_data.hour_blocks(context.features)[:1]
        selection = streamguard_data.select(context, morning, ["HIGH", "MEDIUM"])

        self.assertEqual(len(selection.features), 2)
        self.assertEqual(len(selection.alerts), 1)
        self.assertEqual(len(selection.model_scores), 2)
        self.assertEqual(selection.rule_count, 1)
        self.assertEqual(selection.model_count, 1)

    def test_block_summary_reports_aggregate_counts_only(self):
        context = self._context()
        summary = streamguard_data.block_summary(
            context.features, context.alerts, context.model_scores
        )
        self.assertEqual(
            list(summary.columns),
            [
                "Hour block (UTC)",
                "Account windows",
                "Rule candidates",
                "Model candidates",
            ],
        )
        self.assertEqual(len(summary), 2)
        first = summary.iloc[0]
        self.assertEqual(first["Hour block (UTC)"], "2026-10-28 10:00")
        self.assertEqual(int(first["Account windows"]), 2)
        self.assertEqual(int(first["Rule candidates"]), 1)
        self.assertEqual(int(first["Model candidates"]), 1)
        second = summary.iloc[1]
        self.assertEqual(int(second["Rule candidates"]), 1)
        self.assertEqual(int(second["Model candidates"]), 1)
        empty = streamguard_data.block_summary(
            pd.DataFrame(), pd.DataFrame(), pd.DataFrame()
        )
        self.assertTrue(empty.empty)
        self.assertEqual(list(empty.columns), list(summary.columns))

    def test_app_context_optional_artifacts_default_empty(self):
        context = self._context()
        self.assertEqual(context.cv, {})
        self.assertEqual(context.explain, {})
        self.assertTrue(context.explain_local.empty)
        self.assertEqual(context.forest, {})
        self.assertFalse(context.has_cv)
        self.assertFalse(context.has_explain)
        self.assertFalse(context.has_forest)


class ChartTests(unittest.TestCase):
    def test_activity_frame_and_chart_use_hour_labels(self):
        summary = pd.DataFrame(
            {
                "Hour block (UTC)": ["2026-10-28 10:00", "2026-10-28 14:00"],
                "Account windows": [863, 12214],
                "Rule candidates": [6, 104],
                "Model candidates": [13, 244],
            }
        )
        frame = streamguard_charts.activity_frame(summary)
        self.assertEqual(frame["Hour"].tolist(), ["10:00", "14:00"])
        self.assertEqual(frame["Account windows"].tolist(), [863, 12214])

        chart = streamguard_charts.activity_chart(summary)
        spec = chart.to_dict()
        self.assertEqual(len(spec["layer"]), 2)
        self.assertEqual(
            spec["layer"][0]["encoding"]["y"]["field"], "Account windows"
        )
        self.assertIsNone(
            streamguard_charts.activity_chart(summary.iloc[0:0])
        )

    def test_block_mix_frame_classifies_and_excludes_clean_rows(self):
        scores = pd.DataFrame(
            {
                "window_start": pd.to_datetime(
                    [
                        "2026-10-28T10:00:00Z",
                        "2026-10-28T10:05:00Z",
                        "2026-10-28T14:00:00Z",
                        "2026-10-28T14:05:00Z",
                    ],
                    utc=True,
                ),
                "is_rule_alert": [True, False, True, False],
                "is_anomaly": [False, True, True, False],
            }
        )
        frame = streamguard_charts.block_mix_frame(scores)
        found = {
            (row.Hour, row.Segment, int(row.Count))
            for row in frame.itertuples()
        }
        self.assertEqual(
            found,
            {
                ("10:00", "Rules only", 1),
                ("10:00", "Model only", 1),
                ("14:00", "Both", 1),
            },
        )
        self.assertEqual(len(frame), 3)
        self.assertEqual(
            frame["Order"].tolist(),
            [2, 0, 1],
        )

    def test_block_mix_chart_has_semantic_domain_and_empty_guard(self):
        scores = pd.DataFrame(
            {
                "window_start": pd.to_datetime(
                    ["2026-10-28T10:00:00Z", "2026-10-28T14:00:00Z"], utc=True
                ),
                "is_rule_alert": [True, False],
                "is_anomaly": [False, True],
            }
        )
        chart = streamguard_charts.block_mix_chart(scores)
        spec = chart.to_dict()
        self.assertEqual(
            spec["encoding"]["color"]["scale"]["domain"],
            ["Rules only", "Both", "Model only"],
        )
        self.assertIsNone(streamguard_charts.block_mix_chart(pd.DataFrame()))
        self.assertTrue(
            streamguard_charts.block_mix_frame(pd.DataFrame()).empty
        )
        clean = pd.DataFrame(
            {
                "window_start": pd.to_datetime(["2026-10-28T10:00:00Z"], utc=True),
                "is_rule_alert": [False],
                "is_anomaly": [False],
            }
        )
        self.assertIsNone(streamguard_charts.block_mix_chart(clean))

    def test_pattern_recall_frame_orders_patterns_and_methods(self):
        per_pattern = {
            "isolation_forest": {
                "COORDINATED_CLUSTER": {
                    "injected": 104,
                    "detected": 93,
                    "recall": 0.8942,
                },
                "BURST_SPAM": {"injected": 87, "detected": 74, "recall": 0.8506},
            },
            "rules": {
                "BURST_SPAM": {"injected": 87, "detected": 87, "recall": 1.0},
                "COORDINATED_CLUSTER": {
                    "injected": 104,
                    "detected": 104,
                    "recall": 1.0,
                },
            },
        }
        frame = streamguard_charts.pattern_recall_frame(per_pattern)
        self.assertEqual(
            frame["Code"].drop_duplicates().tolist(),
            ["BURST_SPAM", "COORDINATED_CLUSTER"],
        )
        self.assertEqual(
            frame["Pattern"].drop_duplicates().tolist(),
            ["Burst spam", "Coordinated cluster"],
        )
        self.assertEqual(
            frame["Method"].tolist(),
            [
                "Isolation Forest",
                "Rules",
                "Isolation Forest",
                "Rules",
            ],
        )
        self.assertEqual(frame.loc[0, "Detected"], 74)
        self.assertAlmostEqual(frame.loc[0, "Recall"], 0.8506)

    def test_pattern_recall_frame_derives_recall_and_skips_malformed(self):
        frame = streamguard_charts.pattern_recall_frame(
            {
                "isolation_forest": {
                    "LINK_FARM": {"injected": 10, "detected": 5},
                    "DELETE_REPOST": "not-a-mapping",
                },
                "rules": None,
            }
        )
        self.assertEqual(len(frame), 1)
        self.assertEqual(frame.loc[0, "Code"], "LINK_FARM")
        self.assertEqual(frame.loc[0, "Method"], "Isolation Forest")
        self.assertAlmostEqual(frame.loc[0, "Recall"], 0.5)
        self.assertTrue(
            streamguard_charts.pattern_recall_frame({}).empty
        )
        self.assertTrue(
            streamguard_charts.pattern_recall_frame(None).empty
        )

    def test_pattern_recall_chart_uses_semantic_colors_and_empty_guard(self):
        per_pattern = {
            "isolation_forest": {
                "BURST_SPAM": {"injected": 87, "detected": 74, "recall": 0.8506}
            },
            "rules": {
                "BURST_SPAM": {"injected": 87, "detected": 87, "recall": 1.0}
            },
        }
        chart = streamguard_charts.pattern_recall_chart(per_pattern)
        spec = chart.to_dict()
        self.assertEqual(
            spec["encoding"]["color"]["scale"]["domain"],
            ["Isolation Forest", "Rules"],
        )
        self.assertEqual(
            spec["encoding"]["color"]["scale"]["range"],
            [streamguard_style.PALETTE["model"], streamguard_style.PALETTE["rules"]],
        )
        self.assertIsNone(streamguard_charts.pattern_recall_chart({}))
        self.assertEqual(
            streamguard_charts.pattern_label("DELETE_REPOST"),
            "Delete & repost",
        )
        self.assertEqual(
            streamguard_charts.pattern_label("SOME_NEW_PATTERN"),
            "Some New Pattern",
        )

    def test_method_mix_frame_and_chart_composition(self):
        frame = streamguard_charts.method_mix_frame(19, 1449, 2065)
        self.assertEqual(frame["Segment"].tolist(), ["Rules only", "Both", "Model only"])
        self.assertEqual(frame["Count"].tolist(), [19, 1449, 2065])
        self.assertAlmostEqual(frame["Share"].sum(), 1.0)
        self.assertAlmostEqual(frame.loc[2, "Share"], 2065 / 3533)

        chart = streamguard_charts.method_mix_chart(19, 1449, 2065)
        spec = chart.to_dict()
        self.assertEqual(
            spec["encoding"]["color"]["scale"]["domain"],
            ["Rules only", "Both", "Model only"],
        )
        self.assertEqual(
            spec["encoding"]["color"]["scale"]["range"],
            [
                streamguard_style.PALETTE["rules"],
                streamguard_style.PALETTE["both"],
                streamguard_style.PALETTE["model"],
            ],
        )
        self.assertIsNone(streamguard_charts.method_mix_chart(0, 0, 0))
        self.assertEqual(
            streamguard_charts.method_mix_frame(0, 0, 0)["Share"].tolist(),
            [0.0, 0.0, 0.0],
        )

    def test_rule_trigger_chart_domain_and_empty_guard(self):
        frame = pd.DataFrame(
            {
                "Rule": ["Post volume", "Link volume"],
                "Count": [539, 587],
                "Share": [0.367, 0.400],
            }
        )
        chart = streamguard_charts.rule_trigger_chart(frame)
        spec = chart.to_dict()
        encoding = spec["layer"][0]["encoding"]
        self.assertEqual(encoding["x"]["scale"]["domain"], [0, 587 * 1.22])
        self.assertEqual(encoding["y"]["sort"], ["Post volume", "Link volume"])
        self.assertIsNone(streamguard_charts.rule_trigger_chart(None))
        self.assertIsNone(
            streamguard_charts.rule_trigger_chart(pd.DataFrame())
        )

    def test_sensitivity_frame_and_charts_normalize(self):
        sensitivity = [
            {
                "contamination": 0.05,
                "model_candidates": 8781,
                "overlap_candidates": 1468,
                "rules_only": 0,
                "model_only": 7313,
                "jaccard_overlap": 0.1672,
            },
            {
                "contamination": 0.01,
                "model_candidates": 1758,
                "overlap_candidates": 1197,
                "rules_only": 271,
                "model_only": 561,
                "jaccard_overlap": 0.5899,
            },
            "not-a-mapping",
        ]
        frame = streamguard_charts.sensitivity_frame(sensitivity)
        self.assertEqual(frame["Label"].tolist(), ["1%", "5%"])
        self.assertEqual(frame["Model candidates"].tolist(), [1758, 8781])
        self.assertTrue(streamguard_charts.sensitivity_frame(None).empty)

        volume = streamguard_charts.sensitivity_volume_chart(sensitivity)
        volume_spec = volume.to_dict()
        self.assertEqual(
            volume_spec["layer"][0]["encoding"]["x"]["sort"], ["1%", "5%"]
        )
        jaccard = streamguard_charts.sensitivity_jaccard_chart(sensitivity)
        jaccard_spec = jaccard.to_dict()
        self.assertEqual(
            jaccard_spec["layer"][0]["encoding"]["y"]["scale"]["domain"], [0, 1]
        )
        self.assertIsNone(streamguard_charts.sensitivity_volume_chart([]))
        self.assertIsNone(streamguard_charts.sensitivity_jaccard_chart(None))

    def test_charts_carry_screen_reader_descriptions(self):
        mix = streamguard_charts.method_mix_chart(1, 2, 3)
        self.assertIn("rules only", mix.to_dict()["description"])
        trigger_frame = pd.DataFrame(
            {"Rule": ["Post volume"], "Count": [10], "Share": [1.0]}
        )
        trigger = streamguard_charts.rule_trigger_chart(trigger_frame)
        self.assertIn("rule fired", trigger.to_dict()["description"])
        sensitivity = [
            {
                "contamination": 0.02,
                "model_candidates": 10,
                "overlap_candidates": 5,
                "rules_only": 1,
                "model_only": 4,
                "jaccard_overlap": 0.5,
            }
        ]
        volume = streamguard_charts.sensitivity_volume_chart(sensitivity)
        self.assertIn("contamination", volume.to_dict()["description"])
        jaccard = streamguard_charts.sensitivity_jaccard_chart(sensitivity)
        self.assertIn("Jaccard", jaccard.to_dict()["description"])


class UiHelperTests(unittest.TestCase):
    def test_number_formatters_handle_values_and_missing_data(self):
        self.assertEqual(streamguard_style.fmt_int(175718), "175,718")
        self.assertEqual(streamguard_style.fmt_int(None), "—")
        self.assertEqual(streamguard_style.fmt_float(0.81984, 3), "0.820")
        self.assertEqual(streamguard_style.fmt_float(float("nan")), "—")

    def test_percentage_formatter_converts_fractions(self):
        self.assertEqual(streamguard_style.fmt_pct(0.0075), "0.8%")
        self.assertEqual(streamguard_style.fmt_pct(0.4101, 2), "41.01%")
        self.assertEqual(streamguard_style.fmt_pct(None), "—")

    def test_table_html_escapes_untrusted_text_and_aligns_numbers(self):
        markup = streamguard_ui.table_html(
            ["Pattern", "<script>"],
            [["BURST_SPAM", "<img src=x onerror=alert(1)>"], ["LINK_FARM", 12]],
            numeric=(1,),
            caption="Planted patterns",
        )
        self.assertIn("&lt;script&gt;", markup)
        self.assertNotIn("<script>", markup)
        self.assertNotIn("<img src=x", markup)
        self.assertEqual(markup.count('class="num"'), 3)
        self.assertIn("<caption>Planted patterns</caption>", markup)
        self.assertIn('role="region"', markup)
        self.assertIn('aria-label="Planted patterns"', markup)
        self.assertIn('tabindex="0"', markup)
        self.assertIn("—", streamguard_ui.table_html(["A"], [[None]]))

    def test_hero_kpi_and_stylesheet_markup_are_complete(self):
        cards = [
            {
                "label": "Windows",
                "value": "175,718",
                "sub": "5 hour-blocks",
                "accent": streamguard_style.PALETTE["model"],
            }
        ]
        grid = streamguard_ui.kpi_grid_html(cards)
        self.assertIn("sg-kpi-grid", grid)
        self.assertIn("175,718", grid)
        self.assertIn("5 hour-blocks", grid)
        self.assertIn(streamguard_style.PALETTE["model"], grid)

        hero = streamguard_ui.hero_html(
            "StreamGuard",
            "Anomaly review",
            pills=["175,718 windows"],
            eyebrow="Demo",
        )
        self.assertIn("sg-hero", hero)
        self.assertIn("175,718 windows", hero)
        self.assertIn("Demo", hero)
        self.assertIn('aria-label="StreamGuard shield"', streamguard_ui.logo_svg())
        self.assertIn(streamguard_style.PALETTE["primary"], streamguard_ui.CSS)
        self.assertIn(":focus-visible", streamguard_ui.CSS)
        self.assertIn("prefers-contrast: more", streamguard_ui.CSS)
        self.assertIn("forced-colors: active", streamguard_ui.CSS)
        self.assertNotIn("$", streamguard_ui.CSS)

    def test_muted_text_meets_wcag_aa_on_canvas(self):
        def luminance(hex_color):
            channels = [
                int(hex_color[index : index + 2], 16) / 255
                for index in (1, 3, 5)
            ]
            linear = [
                channel / 12.92
                if channel <= 0.04045
                else ((channel + 0.055) / 1.055) ** 2.4
                for channel in channels
            ]
            return (
                0.2126 * linear[0]
                + 0.7152 * linear[1]
                + 0.0722 * linear[2]
            )

        def contrast(first, second):
            a, b = luminance(first), luminance(second)
            return (max(a, b) + 0.05) / (min(a, b) + 0.05)

        self.assertGreaterEqual(
            contrast(
                streamguard_style.PALETTE["muted"],
                streamguard_style.PALETTE["canvas"],
            ),
            4.5,
        )

    def test_apply_matplotlib_style_uses_shared_palette(self):
        import matplotlib

        streamguard_style.apply_matplotlib_style()
        self.assertEqual(
            matplotlib.rcParams["axes.titlecolor"],
            streamguard_style.PALETTE["ink"],
        )
        self.assertEqual(
            matplotlib.rcParams["axes.facecolor"],
            streamguard_style.PALETTE["surface"],
        )
        cycle = matplotlib.rcParams["axes.prop_cycle"].by_key()["color"]
        self.assertEqual(cycle, list(streamguard_style.CHART_COLORS))
        self.assertFalse(matplotlib.rcParams["axes.spines.top"])

    def test_plot_scripts_use_shared_palette(self):
        project = Path(streamguard_style.__file__).resolve().parent
        for name in ("streamguard_plots.py", "streamguard_benchmark.py"):
            source = (project / name).read_text(encoding="utf-8")
            self.assertIn("apply_matplotlib_style()", source)
            for legacy in ("#1f77b4", "#ff7f0e", "#d62728", "#7f7f7f"):
                self.assertNotIn(legacy, source)
            self.assertNotIn('edgecolor="black"', source)

    def test_sidebar_facts_and_empty_state_escape_text(self):
        facts = streamguard_ui.facts_html(
            [("Account windows", "175,718"), ("<b>bold</b>", "x")]
        )
        self.assertIn("sg-facts", facts)
        self.assertIn("175,718", facts)
        self.assertIn("&lt;b&gt;bold&lt;/b&gt;", facts)
        self.assertNotIn("<b>", facts)

        empty = streamguard_ui.empty_state_html(
            "No data", "Run the pipeline.", "python streamguard_features.py"
        )
        self.assertIn("sg-empty-hint", empty)
        self.assertIn("Run the pipeline.", empty)
        self.assertNotIn("$", empty)

    def test_compact_hero_uses_modifier_class(self):
        compact = streamguard_ui.hero_html("Candidates", "Review queue", compact=True)
        self.assertIn("sg-hero--compact", compact)
        self.assertIn("Candidates", compact)
        regular = streamguard_ui.hero_html("Overview", "Snapshot")
        self.assertNotIn("sg-hero--compact", regular)


class SubmissionPrivacyTests(unittest.TestCase):
    def test_submission_archive_contains_code_but_no_local_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            output_path = Path(temporary) / "StreamGuard_Submission.zip"
            with patch(
                "sys.argv",
                ["make_submission.py", "--output", str(output_path)],
            ):
                with contextlib.redirect_stdout(io.StringIO()):
                    make_submission.main()

            with zipfile.ZipFile(output_path) as archive:
                names = archive.namelist()
                contents = {
                    name: archive.read(name).decode("utf-8", "ignore")
                    for name in names
                    if name.endswith((".md", ".py", ".html", ".json", ".jsonl", ".csv", ".txt", ".toml"))
                    and not name.startswith("tests/")
                }
            self.assertIn("streamguard_app.py", names)
            self.assertIn("streamguard_evaluate.py", names)
            self.assertIn("streamguard_benchmark.py", names)
            self.assertIn("streamguard_data.py", names)
            self.assertIn("streamguard_pages.py", names)
            self.assertIn("streamguard_style.py", names)
            self.assertIn("streamguard_ui.py", names)
            self.assertIn("run_demo.cmd", names)
            self.assertIn("run_sample.cmd", names)
            self.assertIn(".streamlit/config.toml", names)
            self.assertIn("assets/streamguard_logo.svg", names)
            self.assertIn("sample_data/staging/events_normalized.jsonl", names)
            self.assertIn("sample_data/reports/model_scores.csv", names)
            self.assertIn("plots/09_pr_curve.png", names)
            self.assertIn("StreamGuard_Report.md", names)
            self.assertIn("StreamGuard_Presentation.html", names)
            self.assertIn("StreamGuard_Professor_QA_Guide.md", names)
            self.assertIn("tests/test_streamguard.py", names)
            self.assertFalse(any(name.startswith("data/") for name in names))
            self.assertFalse(any("did:plc:" in text for text in contents.values()))


if __name__ == "__main__":
    unittest.main()
