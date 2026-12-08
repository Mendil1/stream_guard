
import argparse
from pathlib import Path

import duckdb


def main():
    parser = argparse.ArgumentParser(
        description="Build 5-minute account activity features for StreamGuard."
    )
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Path to the StreamGuard data directory",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    staging_file = data_dir / "staging" / "events_normalized.jsonl"
    features_dir = data_dir / "features"

    if not staging_file.exists():
        raise FileNotFoundError(
            f"Staging file not found: {staging_file}"
        )

    features_dir.mkdir(parents=True, exist_ok=True)

    parquet_file = features_dir / "account_activity_5min.parquet"
    csv_file = features_dir / "account_activity_5min.csv"

    # Escape the file path for use inside a SQL string.
    sql_path = str(staging_file.resolve()).replace("\\", "/").replace("'", "''")
    parquet_path = str(parquet_file.resolve()).replace("\\", "/").replace("'", "''")
    csv_path = str(csv_file.resolve()).replace("\\", "/").replace("'", "''")

    con = duckdb.connect()

    try:
        con.execute(
            f"""
            CREATE OR REPLACE VIEW events AS
            SELECT *
            FROM read_json_auto(
                '{sql_path}',
                format = 'newline_delimited',
                union_by_name = true
            )
            """
        )

        # Keep post create/delete events only.
        # No post text or account identifiers are exported to the feature files.
        con.execute("""
            CREATE OR REPLACE TABLE account_activity_5min AS
            WITH post_events AS (
                SELECT
                    did,
                    event_time,
                    operation,
                    COALESCE(link_count, 0) AS link_count,
                    text_length,
                    rkey,
                    cursor,
                    received_at,
                    ROW_NUMBER() OVER (
                        PARTITION BY did, collection, rkey, operation, cursor
                        ORDER BY received_at
                    ) AS event_rank
                FROM events
                WHERE event_kind = 'commit'
                  AND collection = 'app.bsky.feed.post'
                  AND operation IN ('create', 'delete')
                  AND did IS NOT NULL
                  AND event_time IS NOT NULL
            ),
            deduplicated_post_events AS (
                SELECT
                    did,
                    event_time,
                    operation,
                    link_count,
                    text_length
                FROM post_events
                WHERE rkey IS NULL
                   OR cursor IS NULL
                   OR event_rank = 1
            ),
            bucketed AS (
                SELECT
                    did,
                    timezone(
                        'UTC',
                        to_timestamp(floor(epoch(event_time) / 300) * 300)
                    ) AS window_start,
                    operation,
                    link_count,
                    text_length
                FROM deduplicated_post_events
            )
            SELECT
                did,
                window_start,
                COUNT(*) FILTER (
                    WHERE operation = 'create'
                ) AS posts_created,
                COUNT(*) FILTER (
                    WHERE operation = 'delete'
                ) AS delete_count,
                COALESCE(
                    SUM(link_count) FILTER (
                        WHERE operation = 'create'
                    ),
                    0
                ) AS links_count,
                ROUND(
                    AVG(text_length) FILTER (
                        WHERE operation = 'create'
                          AND text_length IS NOT NULL
                    ),
                    2
                ) AS avg_text_length,
                ROUND(
                    COUNT(*) FILTER (
                        WHERE operation = 'create'
                    ) / 5.0,
                    2
                ) AS posts_per_minute
            FROM bucketed
            GROUP BY did, window_start
            ORDER BY window_start, did
        """)

        con.execute(
            f"COPY account_activity_5min TO '{parquet_path}' (FORMAT PARQUET)"
        )
        con.execute(
            f"COPY account_activity_5min TO '{csv_path}' "
            "(FORMAT CSV, HEADER TRUE)"
        )

        total_windows = con.execute(
            "SELECT COUNT(*) FROM account_activity_5min"
        ).fetchone()[0]

        total_accounts = con.execute(
            "SELECT COUNT(DISTINCT did) FROM account_activity_5min"
        ).fetchone()[0]

        print("\n=== STREAMGUARD FEATURE BUILD ===")
        print(f"Input events: {staging_file}")
        print(f"Account-window rows: {total_windows}")
        print(f"Distinct accounts: {total_accounts}")
        print(f"Parquet output: {parquet_file}")
        print(f"CSV output: {csv_file}")

        print("\n--- Sample feature rows ---")
        result = con.execute("""
            SELECT
                window_start,
                posts_created,
                delete_count,
                links_count,
                avg_text_length,
                posts_per_minute
            FROM account_activity_5min
            ORDER BY posts_created DESC
            LIMIT 10
        """)
        columns = [item[0] for item in result.description]
        print(" | ".join(columns))

        for row in result.fetchall():
            print(" | ".join(str(value) for value in row))

    finally:
        con.close()


if __name__ == "__main__":
    main()
