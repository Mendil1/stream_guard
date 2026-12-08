#!/usr/bin/env python3
"""Stream public Bluesky Jetstream events into raw and normalized JSONL staging files."""

import argparse
import asyncio
import json
import logging
import os
import signal
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlencode

import websockets
from websockets.exceptions import WebSocketException

DEFAULT_HOST = "jetstream.us-east.bsky.network"
POST_COLLECTION = "app.bsky.feed.post"
STOP = asyncio.Event()


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def ensure_dirs(base: Path):
    (base / "raw").mkdir(parents=True, exist_ok=True)
    (base / "staging").mkdir(parents=True, exist_ok=True)
    (base / "state").mkdir(parents=True, exist_ok=True)
    (base / "logs").mkdir(parents=True, exist_ok=True)


def load_cursor(cursor_path: Path):
    if not cursor_path.exists():
        return None
    try:
        data = json.loads(cursor_path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            raise ValueError("cursor file must contain a JSON object")
        value = data.get("cursor")
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError("cursor must be an integer")
        cursor = value
        if cursor < 0:
            raise ValueError("cursor must be non-negative")
        cursor_type = data.get("cursor_type", "time_us")
        if cursor_type not in {"seq", "time_us"}:
            raise ValueError("cursor_type must be 'seq' or 'time_us'")
        return cursor, cursor_type
    except (OSError, ValueError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid Jetstream cursor file {cursor_path}: {exc}") from exc

def save_cursor(cursor_path: Path, cursor: int):
    data = {
        "cursor": cursor,
        "cursor_type": "seq",
        "updated_at": utc_now(),
    }
    cursor_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def persist_event(raw_file, staging_file, cursor_path, envelope, normalized, cursor):
    raw_line = json.dumps(envelope, ensure_ascii=False, separators=(",", ":")) + "\n"
    normalized_line = json.dumps(normalized, ensure_ascii=False, separators=(",", ":")) + "\n"
    try:
        raw_file.write(raw_line)
        staging_file.write(normalized_line)
        save_cursor(cursor_path, cursor)
    except OSError as exc:
        raise RuntimeError(
            f"Unable to persist Jetstream event at cursor {cursor}; ingestion stopped."
        ) from exc


def event_timestamp(event):
    """Return Jetstream event time as UTC ISO-8601."""
    value = event.get("time")
    if isinstance(value, str):
        try:
            parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.astimezone(timezone.utc).isoformat()

    value = event.get("time_us")
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(value / 1_000_000, tz=timezone.utc).isoformat()
    return None


def unpack_message(message):
    """Return a Jetstream v2 payload and its event kind."""
    if not isinstance(message, dict):
        raise ValueError("event envelope is not a JSON object")
    payload = message.get("payload")
    if not isinstance(payload, dict):
        raise ValueError("event envelope has no object payload")
    event_type = payload.get("$type")
    if not isinstance(event_type, str) or "#" not in event_type:
        raise ValueError("event payload has no recognized $type")
    kind = event_type.rsplit("#", 1)[1]
    if kind not in {"commit", "identity", "account", "sync"}:
        raise ValueError(f"unsupported Jetstream event kind: {kind}")
    return payload, kind


def normalize_event(event, received_at, event_kind="commit", raw_event=None):
    """Create an analyst-friendly record while retaining the raw event separately."""
    commit = event
    record = commit.get("record") or {}
    operation = commit.get("operation")
    collection = commit.get("collection")
    text = record.get("text") if isinstance(record, dict) else None

    # Extract links from common AT Protocol post facets. Text is retained in staging
    # for research, so handle it responsibly and do not publish raw data unnecessarily.
    links = []
    facets = record.get("facets", []) if isinstance(record, dict) else []
    if isinstance(facets, list):
        for facet in facets:
            if not isinstance(facet, dict):
                continue
            for feature in facet.get("features", []) or []:
                if isinstance(feature, dict) and feature.get("$type") == "app.bsky.richtext.facet#link":
                    uri = feature.get("uri")
                    if isinstance(uri, str):
                        links.append(uri)

    did = commit.get("did")
    rkey = commit.get("rkey")
    at_uri = f"at://{did}/{collection}/{rkey}" if did and collection and rkey else None

    return {
        "received_at": received_at,
        "event_time": event_timestamp(commit),
        "event_kind": event_kind,
        "did": did,
        "operation": operation,
        "collection": collection,
        "rkey": rkey,
        "at_uri": at_uri,
        "cursor": commit.get("seq", commit.get("time_us")),
        "record_text": text if isinstance(text, str) else None,
        "text_length": len(text) if isinstance(text, str) else None,
        "links": links,
        "link_count": len(links),
        "reply_parent": ((record.get("reply") or {}).get("parent") if isinstance(record, dict) else None),
        "reply_root": ((record.get("reply") or {}).get("root") if isinstance(record, dict) else None),
        "language_tags": record.get("langs", []) if isinstance(record, dict) else [],
        "record_created_at": record.get("createdAt") if isinstance(record, dict) else None,
        "raw_event": raw_event if raw_event is not None else event,
    }


def build_url(host, cursor):
    params = [("collections", POST_COLLECTION), ("kinds", "commit")]
    if cursor is not None:
        params.append(("cursor", str(cursor)))
    return (
        f"wss://{host}/xrpc/network.bsky.jetstream.subscribeEvents?"
        f"{urlencode(params)}"
    )


def cursor_for_connection(latest_cursor, resume_enabled, has_connected):
    """Use a saved cursor at startup only on request, and always after reconnects."""
    return latest_cursor if resume_enabled or has_connected else None


async def run(args):
    STOP.clear()
    base = Path(args.data_dir).resolve()
    ensure_dirs(base)

    raw_path = base / "raw" / "events.jsonl"
    staging_path = base / "staging" / "events_normalized.jsonl"
    cursor_path = base / "state" / "last_cursor.json"
    log_path = base / "logs" / "ingestion.log"

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_path, encoding="utf-8")],
    )
    logger = logging.getLogger("streamguard")

    initial_cursor = load_cursor(cursor_path) if args.resume else None
    initial_cursor_value = initial_cursor[0] if initial_cursor else None
    initial_cursor_type = initial_cursor[1] if initial_cursor else None
    start_time = time.monotonic()
    received_count = 0
    invalid_count = 0
    filtered_counts = {}
    reconnects = 0
    latest_cursor = initial_cursor_value
    latest_cursor_type = initial_cursor_type
    has_connected = False
    stop_reason = "stopped"

    logger.info("Starting StreamGuard ingestion")
    logger.info("Endpoint host: %s", args.host)
    logger.info("Collection filter: %s", POST_COLLECTION)
    logger.info("Raw output: %s", raw_path)
    logger.info("Normalized output: %s", staging_path)
    logger.info(
        "Resume enabled: %s; starting cursor: %s (%s)",
        args.resume,
        initial_cursor_value,
        initial_cursor_type,
    )

    # Append mode means each run extends the staged dataset. The sequence cursor is
    # checkpointed only after both writes; replayed boundary events are deduplicated
    # during feature generation.
    with raw_path.open("a", encoding="utf-8", buffering=1) as raw_file, \
         staging_path.open("a", encoding="utf-8", buffering=1) as staging_file:

        while not STOP.is_set():
            connection_cursor = cursor_for_connection(
                latest_cursor,
                args.resume,
                has_connected,
            )
            url = build_url(args.host, connection_cursor)
            try:
                logger.info("Connecting to Jetstream (reconnect #%d)", reconnects)
                async with websockets.connect(
                    url,
                    subprotocols=["xrpc.v1.json"],
                    ping_interval=20,
                    ping_timeout=20,
                    close_timeout=10,
                    max_size=4 * 1024 * 1024,
                    open_timeout=20,
                ) as websocket:
                    has_connected = True
                    logger.info("Connected")
                    async for message in websocket:
                        if STOP.is_set():
                            break

                        try:
                            envelope = json.loads(message)
                            event, event_kind = unpack_message(envelope)
                        except (json.JSONDecodeError, ValueError) as exc:
                            invalid_count += 1
                            logger.warning("Skipping invalid message (%s)", exc)
                            continue

                        if event_kind != "commit":
                            filtered_counts[event_kind] = filtered_counts.get(event_kind, 0) + 1
                            continue
                        if event.get("collection") != POST_COLLECTION:
                            filtered_counts["other_commit_collection"] = (
                                filtered_counts.get("other_commit_collection", 0) + 1
                            )
                            continue
                        event_cursor = event.get("seq")
                        if isinstance(event_cursor, bool) or not isinstance(event_cursor, int):
                            invalid_count += 1
                            logger.warning("Skipping commit event with missing or invalid sequence")
                            continue

                        received_at = utc_now()
                        normalized = normalize_event(
                            event,
                            received_at,
                            event_kind=event_kind,
                            raw_event=envelope,
                        )
                        checkpoint_cursor = (
                            event_cursor
                            if latest_cursor is None or latest_cursor_type != "seq"
                            else max(latest_cursor, event_cursor)
                        )
                        persist_event(
                            raw_file,
                            staging_file,
                            cursor_path,
                            envelope,
                            normalized,
                            checkpoint_cursor,
                        )

                        received_count += 1
                        latest_cursor = checkpoint_cursor
                        latest_cursor_type = "seq"
                        if received_count == 1 or received_count % args.log_every == 0:
                            elapsed = max(time.monotonic() - start_time, 0.001)
                            logger.info(
                                "Events=%d rate=%.2f/sec invalid=%d latest_cursor=%s",
                                received_count, received_count / elapsed, invalid_count, latest_cursor
                            )

                        if args.max_events and received_count >= args.max_events:
                            stop_reason = "max_events reached"
                            STOP.set()
                            break
                        if args.duration_seconds and time.monotonic() - start_time >= args.duration_seconds:
                            stop_reason = "duration reached"
                            STOP.set()
                            break
            except asyncio.CancelledError:
                raise
            except (WebSocketException, OSError, asyncio.TimeoutError) as exc:
                reconnects += 1
                logger.warning(
                    "Jetstream connection failed: %s; retrying in %.1f seconds",
                    exc,
                    args.reconnect_delay,
                )
                await asyncio.sleep(args.reconnect_delay)

            if args.duration_seconds and time.monotonic() - start_time >= args.duration_seconds:
                stop_reason = "duration reached"
                break
            if args.max_events and received_count >= args.max_events:
                stop_reason = "max_events reached"
                break

    elapsed = max(time.monotonic() - start_time, 0.001)
    summary = {
        "finished_at": utc_now(),
        "stop_reason": stop_reason,
        "events_written_this_run": received_count,
        "invalid_messages_this_run": invalid_count,
        "filtered_events_this_run": filtered_counts,
        "reconnects": reconnects,
        "elapsed_seconds": round(elapsed, 2),
        "average_events_per_second": round(received_count / elapsed, 3),
        "last_cursor": latest_cursor,
        "cursor_type": latest_cursor_type,
        "raw_file": str(raw_path),
        "normalized_file": str(staging_path),
    }
    summary_path = base / "reports" / f"ingestion_run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Finished: %s", json.dumps(summary, indent=2))


def main():
    parser = argparse.ArgumentParser(description="Ingest public Bluesky Jetstream events into local staging files.")
    parser.add_argument("--data-dir", default="data", help="Root directory for data and logs (default: ./data)")
    parser.add_argument("--host", default=DEFAULT_HOST, help=f"Jetstream host without scheme/path (default: {DEFAULT_HOST})")
    parser.add_argument("--duration-seconds", type=int, default=300, help="Stop after this many seconds; 0 means no time limit (default: 300)")
    parser.add_argument("--max-events", type=int, default=0, help="Stop after this many events; 0 means unlimited")
    parser.add_argument("--log-every", type=int, default=100, help="Log progress every N events")
    parser.add_argument("--reconnect-delay", type=float, default=3.0, help="Seconds to wait before reconnecting")
    parser.add_argument("--resume", action="store_true", help="Resume from the saved Jetstream cursor (may replay boundary events)")
    args = parser.parse_args()

    if args.duration_seconds < 0 or args.max_events < 0 or args.log_every < 1:
        parser.error("duration and max-events must be >= 0; log-every must be >= 1")

    loop = asyncio.new_event_loop()
    asyncio.set_event_loop(loop)

    def request_stop(*_):
        STOP.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        try:
            loop.add_signal_handler(sig, request_stop)
        except NotImplementedError:
            pass

    try:
        loop.run_until_complete(run(args))
    finally:
        loop.close()


if __name__ == "__main__":
    main()
