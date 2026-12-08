"""GCN Notices tools: real-time machine-readable alerts (LVK, IceCube, Swift, Fermi, Einstein Probe, ...)."""

from __future__ import annotations

import re
import time
from datetime import datetime, timezone
from typing import Any

from .. import app, gcn_notices

_TOPIC = re.compile(r"^[A-Za-z0-9._-]{1,200}$")
MAX_HOURS = 24 * 30
MAX_NOTICES = 100


def _format(topic: str) -> str:
    if topic.startswith("gcn.classic.binary."):
        return "binary (not decoded)"
    if ".voevent." in topic:
        return "voevent"
    if topic.startswith("gcn.classic.text."):
        return "text"
    return "json"


@app.mcp.tool()
def list_gcn_notice_topics(contains: str | None = None) -> dict[str, Any]:
    """List the GCN Kafka topics your credentials can read, e.g. to find IceCube or Swift alerts.

    GCN Notices are machine-readable alerts that arrive seconds after a detection,
    before any human-written circular. JSON topics (``gcn.notices.*``, ``igwn.gwalert``)
    and classic text topics are decoded; binary topics are not.

    Args:
        contains: Only topics whose name contains this text (case-insensitive), e.g.
            ``icecube``, ``swift``, ``fermi``, ``igwn``, ``einstein_probe``.
    """
    try:
        topics = gcn_notices.list_topics()
    except gcn_notices.NoticeError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - Kafka connection or auth problems
        return {"error": f"GCN Kafka: {exc}"}
    if contains:
        topics = [t for t in topics if contains.lower() in t.lower()]
    return {"count": len(topics), "topics": [{"topic": t, "format": _format(t)} for t in topics]}


@app.mcp.tool()
def get_gcn_notices(topics: list[str], hours: float = 24.0, max_results: int = 20) -> dict[str, Any]:
    """Recent GCN Notices on the given topics, newest first, decoded where possible.

    Use ``list_gcn_notice_topics`` to find topic names. GCN keeps about the last
    month of notices (25-31 days measured), so older ones are gone (see ``oldest_utc``).
    Large fields, such as the base64 sky maps inside LVK alerts, are replaced by a
    note; use ``analyze_skymap`` on the GraceDB superevent instead. VOEvent notices
    include a ``position`` (time, ra, dec, error_deg) usable for a targeted search.

    Args:
        topics: Topic names, e.g. ``["gcn.notices.icecube.lvk_nu_track_search"]``.
        hours: How far back to read.
        max_results: Maximum notices returned (the newest ones).
    """
    bad = [t for t in topics if not _TOPIC.match(t)]
    if not topics or bad:
        return {"error": f"give valid topic names (invalid: {bad})"}
    if not 0 < hours <= MAX_HOURS:
        return {"error": f"hours must be between 0 and {MAX_HOURS}"}
    max_results = max(1, min(max_results, MAX_NOTICES))
    since = time.time() - hours * 3600
    try:
        messages, complete = gcn_notices.fetch(topics, since, max_results)
    except gcn_notices.NoticeError as exc:
        return {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001 - Kafka connection or auth problems
        return {"error": f"GCN Kafka: {exc}"}

    def utc(ts: float) -> str:
        return datetime.fromtimestamp(ts, timezone.utc).strftime("%Y-%m-%d %H:%M:%S")

    notices = [
        {"topic": m["topic"], "received_utc": utc(m["time"]), **gcn_notices.parse(m["topic"], m["value"])}
        for m in reversed(messages)
    ]
    result: dict[str, Any] = {
        "topics": topics,
        "since_utc": utc(since),
        "count": len(notices),
        "notices": notices,
    }
    if notices:
        result["oldest_utc"] = notices[-1]["received_utc"]
    else:
        result["note"] = "No notices on these topics in this time span."
    if not complete:
        result["incomplete"] = "GCN did not deliver every notice in time; newer ones may be missing."
    return result
