"""Tests for the GCN Notices tools with a fake Kafka consumer (no network, no credentials)."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest

from gracedb_mcp import gcn_notices
from gracedb_mcp.tools import notices

pytest.importorskip("confluent_kafka")

NOW = time.time()


class FakeMessage:
    def __init__(self, topic: str, offset: int, ts: float, value: bytes) -> None:
        self._topic, self._offset, self._ts, self._value = topic, offset, ts, value

    def error(self):
        return None

    def topic(self):
        return self._topic

    def partition(self):
        return 0

    def offset(self):
        return self._offset

    def timestamp(self):
        return (1, int(self._ts * 1000))

    def value(self):
        return self._value


class FakeConsumer:
    """One partition per topic; messages are (unix time, bytes) pairs in offset order."""

    def __init__(self, log: dict[str, list[tuple[float, bytes]]]) -> None:
        self.log, self.assigned, self.closed = log, [], False

    def list_topics(self, timeout=None):
        topics = {t: SimpleNamespace(partitions={0: None}) for t in [*self.log, "__consumer_offsets"]}
        return SimpleNamespace(topics=topics)

    def offsets_for_times(self, tps, timeout=None):
        for tp in tps:
            later = [i for i, (ts, _) in enumerate(self.log[tp.topic]) if ts * 1000 >= tp.offset]
            tp.offset = later[0] if later else -1
        return tps

    def get_watermark_offsets(self, tp, timeout=None):
        return 0, len(self.log[tp.topic])

    def assign(self, tps):
        self.assigned = [(tp.topic, tp.offset) for tp in tps]

    def consume(self, num_messages=1, timeout=None):
        out = []
        for topic, start in self.assigned:
            out += [FakeMessage(topic, i, ts, v) for i, (ts, v) in enumerate(self.log[topic]) if i >= start]
        self.assigned = []
        return out

    def close(self):
        self.closed = True


LVK = json.dumps({
    "superevent_id": "S261208a", "alert_type": "PRELIMINARY",
    "event": {"classification": {"BNS": 0.9}, "skymap": "A" * 50_000},
}).encode()
ICECUBE_OLD = json.dumps({"type": "IceCube LVK Nu Track Search", "reference": {"gcn.notices.LVK.alert": "S261201x"}}).encode()
ICECUBE_NEW = json.dumps({"type": "IceCube LVK Nu Track Search", "reference": {"gcn.notices.LVK.alert": "S261208a"}}).encode()


@pytest.fixture
def kafka(monkeypatch):
    consumer = FakeConsumer({
        "igwn.gwalert": [(NOW - 600, LVK)],
        "gcn.notices.icecube.lvk_nu_track_search": [(NOW - 5 * 86400, ICECUBE_OLD), (NOW - 300, ICECUBE_NEW)],
        "gcn.classic.text.SWIFT_BAT_GRB_POS_ACK": [(NOW - 60, b"TITLE:           GCN/SWIFT NOTICE\nTRIGGER_NUM:     1234567\nGRB_RA:          123.4567d\n")],
    })
    monkeypatch.setattr(gcn_notices, "_consumer", lambda: consumer)
    return consumer


def test_missing_credentials_explain_how_to_get_them(monkeypatch):
    monkeypatch.delenv("GCN_CLIENT_ID", raising=False)
    monkeypatch.delenv("GCN_CLIENT_SECRET", raising=False)
    result = notices.list_gcn_notice_topics()
    assert "gcn.nasa.gov/quickstart" in result["error"]
    assert "GCN_CLIENT_ID" in result["error"]


def test_list_topics_hides_internal_and_filters(kafka):
    result = notices.list_gcn_notice_topics(contains="ICECUBE")
    assert [t["topic"] for t in result["topics"]] == ["gcn.notices.icecube.lvk_nu_track_search"]
    every = notices.list_gcn_notice_topics()
    assert "__consumer_offsets" not in {t["topic"] for t in every["topics"]}
    assert kafka.closed


def test_get_notices_reads_only_the_time_span_newest_first(kafka):
    result = notices.get_gcn_notices(["gcn.notices.icecube.lvk_nu_track_search", "igwn.gwalert"], hours=1)
    assert result["count"] == 2
    first, second = result["notices"]
    assert first["topic"] == "gcn.notices.icecube.lvk_nu_track_search"  # 5 min ago beats 10 min ago
    assert first["content"]["reference"]["gcn.notices.LVK.alert"] == "S261208a"
    assert second["content"]["superevent_id"] == "S261208a"
    assert second["content"]["event"]["skymap"] == "<50000 characters omitted>"
    assert kafka.closed


def test_get_notices_respects_max_results_and_longer_spans(kafka):
    topic = "gcn.notices.icecube.lvk_nu_track_search"
    assert notices.get_gcn_notices([topic], hours=24 * 7)["count"] == 2
    newest = notices.get_gcn_notices([topic], hours=24 * 7, max_results=1)["notices"]
    assert [n["content"]["reference"]["gcn.notices.LVK.alert"] for n in newest] == ["S261208a"]


def test_classic_text_notices_become_fields(kafka):
    (notice,) = notices.get_gcn_notices(["gcn.classic.text.SWIFT_BAT_GRB_POS_ACK"])["notices"]
    assert notice["format"] == "text"
    assert notice["fields"]["TRIGGER_NUM"] == "1234567"
    assert notice["fields"]["GRB_RA"] == "123.4567d"


def test_empty_span_and_bad_arguments(kafka):
    assert notices.get_gcn_notices(["igwn.gwalert"], hours=0.05)["count"] == 0
    assert "unknown" in notices.get_gcn_notices(["gcn.notices.nope"])["error"]
    assert "valid topic" in notices.get_gcn_notices(["bad topic; rm"])["error"]
    assert "hours" in notices.get_gcn_notices(["igwn.gwalert"], hours=0)["error"]


def test_parse_voevent_and_binary():
    xml = b'<voe:VOEvent><What><Param name="TrigID" value="42"/><Param name="RA" value="10.5"/></What></voe:VOEvent>'
    assert gcn_notices.parse("gcn.classic.voevent.FERMI_GBM_FLT_POS", xml) == {
        "format": "voevent", "params": {"TrigID": "42", "RA": "10.5"},
    }
    assert gcn_notices.parse("gcn.classic.binary.FERMI_GBM_FLT_POS", b"\xff\x00\x81")["format"] == "binary"
