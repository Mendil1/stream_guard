#!/usr/bin/env python3
"""Generate privacy-preserving summaries of staged Jetstream events."""

import argparse
from datetime import timezone
import hashlib
import json
import platform
from pathlib import Path

import duckdb


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description="Summarize StreamGuard staged JSONL events without printing account data."
    )
    parser.add_argument("--data-dir", default="data", help="Root directory used by ingestion")
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        help="Deprecated; record-level examples are no longer printed.",
    )
    args = parser.parse_args()

    base = Path(args.data_dir).resolve()
    staging_file = base / "staging" / "events_normalized.jsonl"
    reports_dir = base / "reports"
    reports_dir.mkdir(parents=True, exist_ok=True)

    if not staging_file.exists() or staging_file.stat().st_size == 0:
        raise SystemExit(f"No staged data found at {staging_file}. Run streamguard_ingest.py first.")

    sql_path = str(staging_file).replace("\\", "/").replace("'", "''")
    con = duckdb.connect()
    try:
        con.execute(
            f"CREATE VIEW events AS "
            f"SELECT * FROM read_json_auto('{sql_path}', format='newline_delimited', "
            "union_by_name=true)"
        )

        total = con.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        kinds = con.execute("""
            SELECT COALESCE(event_kind, 'unknown') AS event_kind, COUNT(*) AS events
            FROM events GROUP BY 1 ORDER BY events DESC
        """).fetchall()
        operations = con.execute("""
            SELECT COALESCE(operation, '(not applicable)') AS operation, COUNT(*) AS events
            FROM events GROUP BY 1 ORDER BY events DESC
        """).fetchall()
        collections = con.execute("""
            SELECT COALESCE(collection, '(not applicable)') AS collection, COUNT(*) AS events
            FROM events GROUP BY 1 ORDER BY events DESC LIMIT 20
        """).fetchall()
        quality = con.execute("""
            SELECT
              COUNT(*) AS rows,
              COUNT_IF(did IS NULL OR did = '') AS missing_did,
              COUNT_IF(event_time IS NULL) AS missing_event_time,
              COUNT_IF(event_kind = 'commit' AND collection IS NULL) AS commit_missing_collection,
              COUNT_IF(
                event_kind = 'commit'
                AND collection = 'app.bsky.feed.post'
                AND operation = 'create'
                AND record_text IS NOT NULL
                AND length(record_text) = 0
              ) AS empty_text_post_creates,
              COUNT_IF(
                event_kind = 'commit'
                AND collection = 'app.bsky.feed.post'
                AND operation IN ('create', 'update', 'delete')
                AND (rkey IS NULL OR cursor IS NULL)
              ) AS post_events_missing_dedup_key,
              COUNT(*) FILTER (
                WHERE event_kind = 'commit'
                  AND collection = 'app.bsky.feed.post'
                  AND operation IN ('create', 'update', 'delete')
                  AND rkey IS NOT NULL
                  AND cursor IS NOT NULL
              ) - COUNT(DISTINCT (did, collection, rkey, operation, cursor)) FILTER (
                WHERE event_kind = 'commit'
                  AND collection = 'app.bsky.feed.post'
                  AND operation IN ('create', 'update', 'delete')
                  AND rkey IS NOT NULL
                  AND cursor IS NOT NULL
              ) AS repeated_post_event_keys,
              COUNT(at_uri) - COUNT(DISTINCT at_uri) AS repeated_at_uri_references,
              ROUND(AVG(text_length) FILTER (
                WHERE event_kind = 'commit'
                  AND collection = 'app.bsky.feed.post'
                  AND operation = 'create'
              ), 2) AS avg_created_post_text_length,
              COALESCE(SUM(link_count) FILTER (
                WHERE event_kind = 'commit'
                  AND collection = 'app.bsky.feed.post'
                  AND operation = 'create'
              ), 0) AS extracted_links_on_post_creates,
              MIN(event_time) AS first_event_time_utc,
              MAX(event_time) AS last_event_time_utc,
              COUNT(DISTINCT did) AS distinct_accounts
            FROM events
        """).fetchone()
    finally:
        con.close()

    quality_names = [
        "rows",
        "missing_did",
        "missing_event_time",
        "commit_missing_collection",
        "empty_text_post_creates",
        "post_events_missing_dedup_key",
        "repeated_post_event_keys",
        "repeated_at_uri_references",
        "avg_created_post_text_length",
        "extracted_links_on_post_creates",
        "first_event_time_utc",
        "last_event_time_utc",
        "distinct_accounts",
    ]
    quality_data = dict(zip(quality_names, quality))
    for field in ("first_event_time_utc", "last_event_time_utc"):
        value = quality_data[field]
        if value is not None:
            if value.tzinfo is None:
                value = value.replace(tzinfo=timezone.utc)
            quality_data[field] = value.astimezone(timezone.utc).isoformat()
    report = {
        "normalized_events": total,
        "staging_sha256": sha256_file(staging_file),
        "python_version": platform.python_version(),
        "duckdb_version": duckdb.__version__,
        "event_kinds": [{"event_kind": kind, "count": count} for kind, count in kinds],
        "operations": [{"operation": operation, "count": count} for operation, count in operations],
        "collections": [{"collection": collection, "count": count} for collection, count in collections],
        "quality": quality_data,
        "privacy_note": "This summary contains aggregate counts only; no account IDs or post text.",
    }

    output_file = reports_dir / "staging_summary.json"
    output_file.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== STREAMGUARD STAGING REPORT ===")
    print(f"Normalized events: {total:,}")
    print("\nEvent kinds:")
    for kind, count in kinds:
        print(f"  {kind:18} {count:>10,}")
    print("\nOperations:")
    for operation, count in operations:
        print(f"  {operation:18} {count:>10,}")
    print("\nData quality:")
    for name, value in zip(quality_names, quality):
        print(f"  {name:36} {value}")
    print(f"\nAggregate report saved to: {output_file}")


if __name__ == "__main__":
    main()
