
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
                columns = {{
                    'event_kind': 'VARCHAR',
                    'collection': 'VARCHAR',
                    'operation': 'VARCHAR',
                    'did': 'VARCHAR',
                    'event_time': 'TIMESTAMPTZ',
                    'rkey': 'VARCHAR',
                    'cursor': 'BIGINT',
                    'received_at': 'TIMESTAMPTZ',
                    'link_count': 'BIGINT',
                    'text_length': 'BIGINT',
                    'record_text': 'VARCHAR',
                    'language_tags': 'VARCHAR[]',
                    'reply_parent': 'JSON',
                    'links': 'VARCHAR[]'
                }}
            )
            """
        )

        # Keep post create/delete events only.
        # Post text is never exported: it is used transiently to count hashtags,
        # mentions and duplicates. The DID is kept locally so events can be
        # grouped by account; detector exports omit it.
        con.execute("""
            CREATE OR REPLACE TABLE account_activity_5min AS
            WITH post_events AS (
                SELECT
                    did,
                    event_time,
                    operation,
                    COALESCE(link_count, 0) AS link_count,
                    text_length,
                    record_text,
                    language_tags,
                    reply_parent,
                    links,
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
                    text_length,
                    record_text,
                    language_tags,
                    reply_parent,
                    links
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
                    text_length,
                    record_text,
                    language_tags,
                    reply_parent,
                    links
                FROM deduplicated_post_events
            ),
            counts AS (
                SELECT
                    did,
                    window_start,
                    COUNT(*) FILTER (
                        WHERE operation = 'create'
                    ) AS posts_created,
                    COUNT(*) FILTER (
                        WHERE operation = 'delete'
                    ) AS delete_count,
                    COUNT(*) FILTER (
                        WHERE operation = 'create'
                          AND text_length IS NOT NULL
                    ) AS posts_with_text,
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
                    ) AS posts_per_minute,
                    COALESCE(
                        len(
                            list_distinct(
                                list_filter(
                                    flatten(list(language_tags)),
                                    tag -> tag IS NOT NULL AND tag <> ''
                                )
                            )
                        ),
                        0
                    ) AS lang_count,
                    ROUND(
                        COUNT(*) FILTER (
                            WHERE operation = 'create'
                              AND len(language_tags) > 0
                              AND NOT list_contains(language_tags, 'en')
                        ) / NULLIF(
                            COUNT(*) FILTER (
                                WHERE operation = 'create'
                                  AND len(language_tags) > 0
                            ),
                            0
                        ),
                        4
                    ) AS non_english_share,
                    ROUND(
                        COUNT(*) FILTER (
                            WHERE operation = 'create'
                              AND reply_parent IS NOT NULL
                        ) / NULLIF(
                            COUNT(*) FILTER (
                                WHERE operation = 'create'
                            ),
                            0
                        ),
                        4
                    ) AS reply_share,
                    COALESCE(
                        SUM(
                            len(
                                regexp_extract_all(
                                    COALESCE(record_text, ''),
                                    '#[A-Za-z0-9_]+'
                                )
                            )
                        ) FILTER (WHERE operation = 'create'),
                        0
                    ) AS hashtag_count,
                    COALESCE(
                        SUM(
                            len(
                                regexp_extract_all(
                                    COALESCE(record_text, ''),
                                    '@[A-Za-z0-9_.-]+'
                                )
                            )
                        ) FILTER (WHERE operation = 'create'),
                        0
                    ) AS mention_count,
                    COALESCE(
                        MAX(text_length) FILTER (
                            WHERE operation = 'create'
                              AND text_length IS NOT NULL
                        ),
                        0
                    ) AS text_length_max,
                    ROUND(
                        COALESCE(
                            STDDEV_SAMP(text_length) FILTER (
                                WHERE operation = 'create'
                                  AND text_length IS NOT NULL
                            ),
                            0
                        ),
                        2
                    ) AS text_length_std,
                    ROUND(
                        COUNT(*) FILTER (
                            WHERE operation = 'create'
                              AND text_length IS NOT NULL
                              AND text_length < 50
                        ) / NULLIF(
                            COUNT(*) FILTER (
                                WHERE operation = 'create'
                                  AND text_length IS NOT NULL
                            ),
                            0
                        ),
                        4
                    ) AS short_post_share
                FROM bucketed
                GROUP BY did, window_start
            ),
            text_copies AS (
                SELECT
                    did,
                    window_start,
                    record_text,
                    COUNT(*) AS copies
                FROM bucketed
                WHERE operation = 'create'
                  AND record_text IS NOT NULL
                GROUP BY did, window_start, record_text
            ),
            duplicate_posts AS (
                SELECT
                    did,
                    window_start,
                    COALESCE(
                        SUM(copies) FILTER (WHERE copies > 1),
                        0
                    ) AS duplicate_posts
                FROM text_copies
                GROUP BY did, window_start
            ),
            link_hosts AS (
                SELECT
                    did,
                    window_start,
                    COUNT(
                        DISTINCT regexp_extract(
                            uri, '^https?://([^/]+)', 1
                        )
                    ) AS unique_link_hosts
                FROM bucketed, UNNEST(links) AS link_rows(uri)
                WHERE operation = 'create'
                  AND uri IS NOT NULL
                  AND uri <> ''
                GROUP BY did, window_start
            )
            SELECT
                counts.did,
                counts.window_start,
                counts.posts_created,
                counts.delete_count,
                counts.links_count,
                counts.avg_text_length,
                counts.posts_per_minute,
                counts.lang_count,
                COALESCE(counts.non_english_share, 0) AS non_english_share,
                COALESCE(counts.reply_share, 0) AS reply_share,
                counts.hashtag_count,
                counts.mention_count,
                counts.text_length_max,
                counts.text_length_std,
                COALESCE(
                    ROUND(
                        COALESCE(duplicate_posts.duplicate_posts, 0)
                        / NULLIF(counts.posts_with_text, 0),
                        4
                    ),
                    0
                ) AS duplicate_text_share,
                COALESCE(counts.short_post_share, 0) AS short_post_share,
                COALESCE(
                    ROUND(
                        counts.links_count / NULLIF(counts.posts_created, 0),
                        4
                    ),
                    0
                ) AS link_density,
                COALESCE(link_hosts.unique_link_hosts, 0) AS unique_link_hosts
            FROM counts
            LEFT JOIN duplicate_posts
                ON counts.did = duplicate_posts.did
               AND counts.window_start = duplicate_posts.window_start
            LEFT JOIN link_hosts
                ON counts.did = link_hosts.did
               AND counts.window_start = link_hosts.window_start
            ORDER BY counts.window_start, counts.did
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
                posts_per_minute,
                lang_count,
                reply_share,
                link_density,
                unique_link_hosts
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
