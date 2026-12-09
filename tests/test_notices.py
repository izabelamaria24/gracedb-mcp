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
        self.log, self.assigned, self.closed, self.unassigned = log, [], False, 0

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

    def unassign(self):
        self.assigned, self.unassigned = [], self.unassigned + 1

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


@pytest.fixture(autouse=True)
def fresh_connection(monkeypatch):
    monkeypatch.setattr(gcn_notices, "_shared", None)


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
    assert not kafka.closed


def test_get_notices_reads_only_the_time_span_newest_first(kafka):
    result = notices.get_gcn_notices(["gcn.notices.icecube.lvk_nu_track_search", "igwn.gwalert"], hours=1)
    assert result["count"] == 2
    first, second = result["notices"]
    assert first["topic"] == "gcn.notices.icecube.lvk_nu_track_search"  # 5 min ago beats 10 min ago
    assert first["content"]["reference"]["gcn.notices.LVK.alert"] == "S261208a"
    assert second["content"]["superevent_id"] == "S261208a"
    assert second["content"]["event"]["skymap"] == "<50000 characters omitted>"
    assert kafka.unassigned == 1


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


def test_voevent_is_detected_by_content_with_position():
    # SVOM streams are named gcn.notices.svom.voevent.* and carry XML, with extra Param attributes.
    xml = (
        b'<?xml version="1.0"?>\n<voe:VOEvent><What>'
        b'<Param name="Burst_Id" value="sb26112602" ucd="meta.id"/>'
        b'<Param ucd="instr" value="ECLAIRs" name="Instrument"/></What>'
        b"<WhereWhen><ISOTime>2026-11-26T19:03:20.546</ISOTime><C1>27.5179</C1><C2>9.6616</C2>"
        b"<Error2Radius>0.1326</Error2Radius></WhereWhen></voe:VOEvent>"
    )
    parsed = gcn_notices.parse("gcn.notices.svom.voevent.eclairs", xml)
    assert parsed["params"] == {"Burst_Id": "sb26112602", "Instrument": "ECLAIRs"}
    assert parsed["position"] == {
        "time": "2026-11-26T19:03:20.546", "ra": "27.5179", "dec": "9.6616", "error_deg": "0.1326",
    }
    assert notices._format("gcn.notices.svom.voevent.eclairs") == "voevent"


def test_only_the_newest_messages_are_read(monkeypatch):
    # LVK alerts embed ~1 MB sky maps; reading a whole busy span used to time out.
    log = [(NOW - 3600 + i, json.dumps({"n": i}).encode()) for i in range(50)]
    consumer = FakeConsumer({"igwn.gwalert": log})
    monkeypatch.setattr(gcn_notices, "_consumer", lambda: consumer)
    original = consumer.assign
    starts = []
    consumer.assign = lambda tps: (starts.extend(tp.offset for tp in tps), original(tps))
    result = notices.get_gcn_notices(["igwn.gwalert"], hours=2, max_results=3)
    assert starts == [47]
    assert [n["content"]["n"] for n in result["notices"]] == [49, 48, 47]
    assert "incomplete" not in result


def test_slow_reads_are_flagged(monkeypatch):
    consumer = FakeConsumer({"igwn.gwalert": [(NOW - 60, b"{}")]})
    consumer.consume = lambda num_messages=1, timeout=None: []
    monkeypatch.setattr(gcn_notices, "_consumer", lambda: consumer)
    monkeypatch.setattr(gcn_notices.time, "monotonic", iter(range(0, 10_000, 100)).__next__)
    assert "incomplete" in notices.get_gcn_notices(["igwn.gwalert"])


def test_one_connection_is_reused_and_replaced_after_a_failure(monkeypatch):
    # GCN rate-limits sign-ins, and every new consumer signs in.
    created = []

    def connect():
        created.append(FakeConsumer({"igwn.gwalert": [(NOW - 60, b"{}")]}))
        return created[-1]

    monkeypatch.setattr(gcn_notices, "_consumer", connect)
    for _ in range(3):
        assert notices.get_gcn_notices(["igwn.gwalert"])["count"] == 1
    notices.list_gcn_notice_topics()
    assert len(created) == 1 and not created[0].closed and created[0].unassigned == 4

    assert "unknown" in notices.get_gcn_notices(["no.such.topic"])["error"]
    assert len(created) == 1

    def broken(timeout=None):
        raise RuntimeError("Broker transport failure")

    created[0].list_topics = broken
    assert "transport" in notices.list_gcn_notice_topics()["error"]
    assert created[0].closed
    assert notices.list_gcn_notice_topics()["count"] == 1
    assert len(created) == 2


class RefusedConsumer(FakeConsumer):
    """GCN refuses the token: metadata requests fail and the reason arrives on poll."""

    def __init__(self, reason: str | None) -> None:
        super().__init__({})
        self.reason, self.attempts = reason, 0

    def list_topics(self, timeout=None):
        self.attempts += 1
        raise RuntimeError('KafkaError{code=_TRANSPORT,str="Broker transport failure"}')

    def poll(self, timeout=None):
        if self.reason:
            gcn_notices._sign_in_errors.append(self.reason)


def test_sign_in_failure_is_reported_at_once_with_the_reason(monkeypatch):
    consumer = RefusedConsumer('{"error":"invalid_client","error_description":"invalid_client_secret"}')
    monkeypatch.setattr(gcn_notices, "_consumer", lambda: consumer)
    error = notices.get_gcn_notices(["igwn.gwalert"])["error"]
    assert error.startswith("GCN sign-in failed:") and "invalid_client_secret" in error
    assert "GCN_CLIENT_SECRET" in error and "rate limit" in error
    assert consumer.attempts == 1 and consumer.closed and gcn_notices._shared is None


def test_unreachable_broker_gives_up_after_the_connect_timeout(monkeypatch):
    consumer = RefusedConsumer(None)
    monkeypatch.setattr(gcn_notices, "_consumer", lambda: consumer)
    monkeypatch.setattr(gcn_notices, "CONNECT_TIMEOUT", 0.0)
    assert "transport" in notices.list_gcn_notice_topics()["error"]
    assert consumer.closed
