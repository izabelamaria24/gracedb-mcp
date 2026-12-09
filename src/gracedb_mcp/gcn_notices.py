"""GCN Notices: machine-readable alerts streamed over Kafka by NASA's General Coordinates Network.

Needs free client credentials from https://gcn.nasa.gov/quickstart in GCN_CLIENT_ID and
GCN_CLIENT_SECRET, and the optional ``gcn-kafka`` package (``pip install gracedb-mcp[gcn]``).
The first call connects and later calls reuse the connection, because GCN rate-limits sign-ins.
Between calls no topic is assigned, so nothing is read in the background.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from collections.abc import Iterator
from typing import Any

MAX_STRING = 2000  # longer strings (e.g. base64 sky maps in LVK alerts) are replaced by a note
_TEXT_LINE = re.compile(r"^([A-Z][A-Z0-9_]*):\s*(.*)$")
_PARAM = re.compile(r"<Param\b([^>]*)>")
_ATTR = re.compile(r'(\w+)="([^"]*)"')
_WHERE_WHEN = {"ISOTime": "time", "C1": "ra", "C2": "dec", "Error2Radius": "error_deg"}


class NoticeError(RuntimeError):
    """A problem the user can fix: missing credentials, package or unknown topic."""


def credentials() -> tuple[str, str] | None:
    client_id, secret = os.environ.get("GCN_CLIENT_ID"), os.environ.get("GCN_CLIENT_SECRET")
    return (client_id, secret) if client_id and secret else None


def _consumer():
    creds = credentials()
    if creds is None:
        raise NoticeError(
            "GCN Notices need free client credentials: create them at https://gcn.nasa.gov/quickstart "
            "and set GCN_CLIENT_ID and GCN_CLIENT_SECRET in the server's environment."
        )
    try:
        from confluent_kafka import KafkaError
        from gcn_kafka import Consumer
    except ImportError:
        raise NoticeError("GCN Notices need gcn-kafka: pip install 'gracedb-mcp[gcn]'") from None

    def on_error(error) -> None:
        if error.code() == KafkaError._AUTHENTICATION:
            _sign_in_errors.append(error.str())

    return Consumer(
        config={"enable.auto.commit": False, "auto.offset.reset": "latest", "error_cb": on_error},
        client_id=creds[0],
        client_secret=creds[1],
        domain=os.environ.get("GCN_DOMAIN", "gcn.nasa.gov"),
    )


CONNECT_TIMEOUT = 15.0
_lock = threading.Lock()
_shared: Any = None
_sign_in_errors: list[str] = []


def _sign_in_error(consumer) -> NoticeError | None:
    # Kafka passes sign-in failures to error_cb only when the consumer is polled.
    with contextlib.suppress(Exception):
        consumer.poll(0)
    if not _sign_in_errors:
        return None
    reason = _sign_in_errors[-1]
    _sign_in_errors.clear()
    return NoticeError(
        f"GCN sign-in failed: {reason}. Check GCN_CLIENT_ID and GCN_CLIENT_SECRET; "
        "if GCN reports a rate limit, wait a few minutes before trying again."
    )


def _connect() -> Any:
    _sign_in_errors.clear()
    consumer = _consumer()
    deadline = time.monotonic() + CONNECT_TIMEOUT
    while True:
        try:
            consumer.list_topics(timeout=1.0)
            return consumer
        except Exception:
            error = _sign_in_error(consumer)
            if error is None and time.monotonic() < deadline:
                continue
            with contextlib.suppress(Exception):
                consumer.close()
            if error is not None:
                raise error from None
            raise


@contextlib.contextmanager
def _session() -> Iterator[Any]:
    """The process's one consumer, used by one call at a time."""
    global _shared
    with _lock:
        if _shared is None:
            _shared = _connect()
        try:
            yield _shared
        except NoticeError:
            raise
        except Exception:
            # The connection may be broken (e.g. a refused token refresh); reconnect next call.
            error = _sign_in_error(_shared)
            with contextlib.suppress(Exception):
                _shared.close()
            _shared = None
            if error is not None:
                raise error from None
            raise
        finally:
            if _shared is not None:
                _shared.unassign()


def list_topics(timeout: float = 15.0) -> list[str]:
    with _session() as consumer:
        metadata = consumer.list_topics(timeout=timeout)
    return sorted(t for t in metadata.topics if not t.startswith("__"))


def fetch(
    topics: list[str], since: float, max_messages: int, timeout: float = 30.0
) -> tuple[list[dict[str, Any]], bool]:
    """The newest ``max_messages`` on ``topics`` published after unix time ``since``,
    oldest first, and whether every partition was read to its end within ``timeout``."""
    from confluent_kafka import TopicPartition

    with _session() as consumer:
        metadata = consumer.list_topics(timeout=timeout)
        unknown = [t for t in topics if t not in metadata.topics]
        if unknown:
            raise NoticeError(f"unknown or unauthorised topics: {unknown}; see list_gcn_notice_topics")
        wanted = [
            TopicPartition(topic, p, int(since * 1000))
            for topic in topics for p in metadata.topics[topic].partitions
        ]
        start = [tp for tp in consumer.offsets_for_times(wanted, timeout=timeout) if tp.offset >= 0]
        # Stop at each partition's current end so the call returns instead of waiting for new alerts.
        end = {(tp.topic, tp.partition): consumer.get_watermark_offsets(tp, timeout=timeout)[1] for tp in start}
        for tp in start:
            # Only the newest messages can be returned, so skip older ones (LVK alerts carry sky maps).
            tp.offset = max(tp.offset, end[(tp.topic, tp.partition)] - max_messages)
        start = [tp for tp in start if tp.offset < end[(tp.topic, tp.partition)]]
        if not start:
            return [], True
        consumer.assign(start)
        pending = {(tp.topic, tp.partition) for tp in start}
        messages, deadline = [], time.monotonic() + timeout
        while pending and time.monotonic() < deadline:
            for msg in consumer.consume(num_messages=100, timeout=1.0):
                if msg.error():
                    continue
                key = (msg.topic(), msg.partition())
                messages.append({"topic": msg.topic(), "time": msg.timestamp()[1] / 1000, "value": msg.value()})
                if msg.offset() + 1 >= end[key]:
                    pending.discard(key)
    messages.sort(key=lambda m: m["time"])
    return messages[-max_messages:], not pending


def _shrink(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _shrink(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_shrink(v) for v in value]
    if isinstance(value, str) and len(value) > MAX_STRING:
        return f"<{len(value)} characters omitted>"
    return value


def _voevent(xml: str) -> dict[str, Any]:
    params = {}
    for tag in _PARAM.findall(xml):
        attrs = dict(_ATTR.findall(tag))
        if "name" in attrs and "value" in attrs:
            params[attrs["name"]] = attrs["value"]
    position = {}
    for tag, key in _WHERE_WHEN.items():
        match = re.search(rf"<{tag}>\s*([^<]+?)\s*</{tag}>", xml)
        if match:
            position[key] = match[1]
    result: dict[str, Any] = {"format": "voevent", "params": params}
    if position:
        result["position"] = position
    return result if params or position else {"format": "voevent", "xml": _shrink(xml)}


def parse(topic: str, value: bytes | None) -> dict[str, Any]:
    """Decode a notice: JSON, VOEvent XML (params plus time and sky position) or classic text."""
    if not value:
        return {"format": "empty"}
    try:
        text = value.decode("utf-8")
    except UnicodeDecodeError:
        return {"format": "binary", "note": f"{len(value)} bytes; use the JSON, text or VOEvent version of this topic"}
    if text.lstrip().startswith("<"):
        return _voevent(text)
    try:
        return {"format": "json", "content": _shrink(json.loads(text))}
    except json.JSONDecodeError:
        pass
    fields = {}
    for line in text.splitlines():
        match = _TEXT_LINE.match(line.strip())
        if match:
            fields[match[1]] = match[2].strip()
    return {"format": "text", "fields": fields} if fields else {"format": "text", "text": _shrink(text)}
