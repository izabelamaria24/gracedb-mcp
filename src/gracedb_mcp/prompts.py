"""MCP prompts: reusable workflows that chain the tools."""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

from mcp.shared.exceptions import MCPError
from mcp.types import INVALID_PARAMS

from . import app
from .tools.alerts import GRACEDB_TIME, _gracedb_time

_AUDIENCES = {
    "scientist": "Write for a gravitational-wave scientist: precise, with units and uncertainties.",
    "student": "Write for a physics student: explain each term (FAR, p_astro, chirp mass) briefly.",
    "public": "Write for the general public: no jargon, use analogies, keep it short.",
}

_CATEGORIES = {
    "Production": (
        "If nothing matches, say so plainly. The detectors may be between observing runs; "
        "offer to list the most recent alerts instead (search without a start time, "
        "max_results=5)."
    ),
    "MDC": (
        "These are simulated signals from GraceDB's mock data challenge, created about "
        "hourly to exercise the alert pipeline. Say clearly at the top that none of them "
        "is a real detection."
    ),
    "Test": "These are test events, not real detections; say so at the top.",
}


_GRB_WINDOW = (
    "A short burst from a merger arrives seconds after it (GRB 170817A came 1.7 s after "
    "GW170817); LVK's own coincidence search accepts a burst from 1 s before to 5 s after "
    "the merger. Long bursts come from collapsing stars, so no merger is expected; say so."
)
# source: (topics, description, how to read the notices, coincidence window)
_TRIGGERS = {
    "fermi": (
        [
            "gcn.classic.voevent.FERMI_GBM_FLT_POS",
            "gcn.classic.voevent.FERMI_GBM_GND_POS",
            "gcn.classic.voevent.FERMI_GBM_FIN_POS",
        ],
        "Fermi GBM gamma-ray bursts",
        (
            "Each burst sends several notices as its position is refined (flight, ground, final); "
            "group them by TrigID in `params` and use the latest. Long_short in `params` says "
            "whether the burst is SHORT or LONG."
        ),
        _GRB_WINDOW,
    ),
    "swift": (
        ["gcn.classic.voevent.SWIFT_BAT_GRB_POS_ACK"],
        "Swift BAT gamma-ray bursts",
        "Swift positions are good to a few arcminutes.",
        _GRB_WINDOW,
    ),
    "svom": (
        ["gcn.notices.svom.voevent.eclairs"],
        "SVOM ECLAIRs gamma-ray bursts",
        "Burst_Id in `params` names the burst.",
        _GRB_WINDOW,
    ),
    "icecube": (
        ["gcn.classic.voevent.ICECUBE_ASTROTRACK_GOLD", "gcn.classic.voevent.ICECUBE_ASTROTRACK_BRONZE"],
        "IceCube high-energy neutrino tracks",
        "Gold tracks are more likely astrophysical than bronze ones.",
        (
            "Searches for neutrinos from mergers usually allow 500 s either side. A binary merger "
            "is not an expected source of high-energy neutrinos, so treat a match as a lead."
        ),
    ),
    "einstein_probe": (
        ["gcn.notices.einstein_probe.wxt.alert"],
        "Einstein Probe WXT X-ray transients",
        (
            "These are JSON: the time is `trigger_time`, the position ra and dec, and the error "
            "radius `ra_dec_error`, all in degrees."
        ),
        (
            "X-ray transients have no standard window and may be seen well after the event; "
            "report superevents in the hour before the trigger and treat a match as weak."
        ),
    ),
}
MAX_NOTICE_HOURS = 24 * 30


def _argument_error(message: str) -> MCPError:
    # Other exceptions reach the client as a bare "Internal server error".
    return MCPError(code=INVALID_PARAMS, message=message)


def _check_event(event: str) -> None:
    if not app.SAFE_ID.match(event):
        raise _argument_error(f"invalid event name: {event!r}")


@app.mcp.prompt(title="Gravitational-wave alert briefing")
def alert_briefing(hours: int = 24, max_far: float = 3.8e-7, category: str = "Production") -> str:
    """Brief me on new gravitational-wave alerts from the last few hours.

    Use category "MDC" to try the workflow on simulated alerts, which GraceDB creates
    about hourly even between observing runs.
    """
    if category not in _CATEGORIES:
        raise _argument_error(f"category must be one of {sorted(_CATEGORIES)}")
    end = datetime.now(timezone.utc)
    start = end - timedelta(hours=hours)
    return f"""Brief me on gravitational-wave alerts from the last {hours} hours.

1. Call `search_superevents` with start="{start.strftime(GRACEDB_TIME)}", \
end="{end.strftime(GRACEDB_TIME)}", max_far={max_far:g} (false alarms about \
{max_far * 86400 * 30:.1g} times per month) and category="{category}".
2. {_CATEGORIES[category]}
3. For each superevent:
   - `get_event_labels`: flag retractions (ADVNO), data-quality vetoes (DQV) and \
injections (INJ) first, because they change everything else. If a label has no meaning \
listed, mention it without guessing what it means.
   - `get_event_metadata`: classification (BNS, NSBH, BBH, Terrestrial) and \
astrophysical probability.
   - `analyze_skymap`: 90% credible area and distance. If a sky-map image such as \
`bayestar.png` is in `available_files`, also download it with `download_event_files` and \
look at it through the returned resource URI.
   - `search_gcn_circulars` with the superevent id: any follow-up reports so far \
(none is normal in the first hour).
4. Report a one-line verdict per event (id, most likely class, significance, retracted or \
not), then a short paragraph each: significance in plain terms, classification, human \
review status, and localisation (90% area in square degrees, distance, and where on the \
sky from the image, if you have it).

These are low-latency results that may still change. Public strain data does not exist \
yet for recent alerts, so do not call the strain tools."""


@app.mcp.prompt(title="Gravitational-wave event dossier")
def event_dossier(event: str, audience: str = "scientist") -> str:
    """Everything about one event: significance, review, source, sky map and data."""
    _check_event(event)
    if audience not in _AUDIENCES:
        raise _argument_error(f"audience must be one of {sorted(_AUDIENCES)}")
    return f"""Write a dossier on the gravitational-wave event {event}.

1. Resolve both names: `get_catalog_event` accepts a GraceDB id (S...) or a catalogue \
name (GW...) and returns the final parameters plus `gracedb_id`. If it reports the event \
is not in a catalogue, say so (it may be unpublished or retracted) and continue with \
GraceDB only.
2. With the GraceDB superevent id (starts with S): `get_event_metadata` (alert-time \
classification, significance, files) and `get_event_labels` (review history, retraction). \
Events before O3 (2019) have no superevent, only an id starting with G; skip this step \
for them.
3. Sky map: `analyze_skymap` on the superevent gives the 90% credible area, distance and \
most probable position (it picks the newest map; say which one). If a sky-map image \
(e.g. `bayestar.png`) is available, download it with `download_event_files` and view it \
through the returned resource URI.
4. `check_data_availability` with event="{event}": which detectors have public strain. \
Then `check_data_quality` with event="{event}": mention any vetoed detector or hardware \
injection, ignoring continuous-wave (CW) injections, which run for most of each run.
5. Follow-up: `search_gcn_circulars` with event="{event}" (sort="relevance" if there are \
more than 50). Summarise what other observatories reported: gamma-ray, X-ray, optical, \
radio and neutrino searches, any counterpart candidates and whether they were ruled out. \
Read key reports with `get_gcn_circular`; cite circulars by number with their link.

Structure the dossier as: Summary; Significance and review (including which search \
pipelines found it, from `pipelines` in the metadata); Source (keep alert-time \
classification and final catalogue parameters clearly separate, quoting 90% intervals); \
Sky localisation; Follow-up observations; Public data; Links (GWOSC event page). End \
with: "Data: Gravitational Wave Open Science Center (gwosc.org), CC BY 4.0; follow-up \
reports: NASA GCN Circulars."

{_AUDIENCES[audience]}"""


@app.mcp.prompt(title="Alert classification vs. final result")
def alert_vs_catalog(
    event: str | None = None, catalog: str | None = None, max_events: int = 15
) -> str:
    """Compare low-latency alert classifications with final published parameters."""
    if (event is None) == (catalog is None):
        raise _argument_error("give exactly one of event or catalog")
    if event is not None:
        _check_event(event)
        scope = f"the event {event}"
        listing = f"Use {event} only."
    else:
        scope = f"events in {catalog}"
        listing = (
            f"Call `search_catalog_events` with catalog=\"{catalog}\" and "
            f"max_results={max_events}."
        )
    return f"""How well did the low-latency alert classification predict the final result \
for {scope}?

1. {listing}
2. For each event, `get_catalog_event` gives final masses (mass_1_source, mass_2_source) \
with 90% intervals and the `gracedb_id`. Only superevent ids (starting with S, from O3 \
onwards) can be compared; skip events whose id is missing or starts with G, and count them.
3. For each remaining event, `get_event_metadata` on the GraceDB id gives the alert-time \
`classification`; its largest entry is the alert class.
4. Final class: treat a component below 3 solar masses as a neutron star (the boundary \
the alert classifier uses): both below is BNS, one below is NSBH, neither is BBH. If a \
90% interval straddles 3 solar masses, call the final class ambiguous. A component \
between about 2.2 and 3 solar masses could be a heavy neutron star or a light black hole \
(GW190814's 2.6 solar-mass companion is the classic case): say so instead of presenting \
the label as certain.

Report a table: event, GraceDB id, alert class (with probability), final masses with \
90% intervals, final class, agree (yes / no / ambiguous). Then discuss each disagreement \
in a sentence or two, and give the agreement rate over the events compared."""


@app.mcp.prompt(title="Gravitational-wave alert audit")
def alert_audit(start: str, end: str | None = None, category: str = "Production") -> str:
    """Audit a period's alerts: counts, retractions and why, time to retract, detectors.

    ``start`` and ``end`` are UTC dates or times (``end`` defaults to now), e.g. the O3
    run 2019-04-01 to 2020-03-27 or O4a 2023-05-24 to 2024-01-16.
    """
    if category not in _CATEGORIES:
        raise _argument_error(f"category must be one of {sorted(_CATEGORIES)}")
    try:
        start = _gracedb_time(start)
        end = _gracedb_time(end) if end else datetime.now(timezone.utc).strftime(GRACEDB_TIME)
    except ValueError:
        raise _argument_error("start and end must be ISO-8601 dates or times, e.g. 2023-05-24") from None
    if category == "Production":
        reasons = """2. GraceDB does not record why an alert was retracted. For each retracted \
superevent (all of them if there are at most 15; otherwise significant alerts first, and \
say how many you skipped), call `search_gcn_circulars` with its id, find the circular \
whose subject mentions retraction and read it with `get_gcn_circular`. Summarise the \
stated reason in a few words. Use the audit's `hints` labels (DQV, detector NO labels, \
EARLY_WARNING) as supporting evidence. If there is no retraction circular, write "no \
reason published"."""
    else:
        reasons = f"""2. {_CATEGORIES[category]} They have no GCN Circulars, so skip the \
retraction reasons."""
    return f"""Audit the gravitational-wave alerts created between {start} and {end} UTC.

1. Call `audit_alerts` with start="{start}", end="{end}" and category="{category}".
{reasons}
3. Report:
   - Headline numbers: superevents, significant public alerts, low-significance alerts, \
retractions (how many were significant alerts, and the retraction rate), and time to \
retraction (median and range, in minutes or hours as fits). Point out outliers, such as \
an alert retracted days later.
   - A retraction table: id, date, pipeline and search, detectors, false-alarm rate, \
alert type, time to retraction, reason, circular number.
   - Group the reasons into a few kinds and count them.
   - Significant alerts by detector network and by pipeline, with a sentence on what \
stands out (single-detector alerts, or one pipeline behind several retractions).

Counts come from GraceDB labels: GCN_PRELIM_SENT (significant alert), \
LOW_SIGNIF_PRELIM_SENT (low-significance alert, O4 onwards only) and ADVNO (retracted). \
The pipeline is the one that produced the preferred event, not every pipeline that found \
the signal. If the period has no superevents, the detectors were probably between \
observing runs; say so instead of reporting zeros as a finding."""


@app.mcp.prompt(title="Gravitational-wave check of new GCN triggers")
def trigger_followup(source: str = "fermi", hours: int = 72) -> str:
    """Take new gamma-ray, neutrino or X-ray alerts from GCN Notices and check each for a
    gravitational-wave counterpart: GraceDB in real time, public data when released.

    ``source`` is one of fermi, swift, svom, icecube or einstein_probe. Needs GCN
    credentials (GCN_CLIENT_ID, GCN_CLIENT_SECRET) and the gcn extra.
    """
    if source not in _TRIGGERS:
        raise _argument_error(f"source must be one of {sorted(_TRIGGERS)}")
    if not 0 < hours <= MAX_NOTICE_HOURS:
        raise _argument_error(f"hours must be between 1 and {MAX_NOTICE_HOURS} (GCN keeps about a month)")
    topics, description, reading, window = _TRIGGERS[source]
    return f"""Check the {description} announced in the last {hours} hours for a \
gravitational-wave counterpart.

1. Call `get_gcn_notices` with topics={json.dumps(topics)}, hours={hours} and \
max_results=20. If it returns an error about credentials or the gcn extra, pass on how to \
fix it and stop. If an error names an unknown topic, find the current name with \
`list_gcn_notice_topics`. If there are no notices, say so; GCN keeps about a month.
2. List the triggers, one row each: id, time (UTC), RA, Dec and error radius in degrees. \
VOEvent notices carry these in `position` (time, ra, dec, `error_deg`). {reading} Follow \
up the 3 most recent triggers and say how many you skipped.
3. For each trigger you follow up:
   - `utc_to_gps` on the trigger time.
   - `search_superevents` with start and end 1 hour either side of the trigger (UTC, \
"YYYY-MM-DD HH:MM:SS") and category="Production". This filters on creation time, which is \
seconds to minutes after the merger, so compare each superevent's `t_0` (GPS) with the \
trigger's GPS time. {window}
   - For each superevent inside the window: `get_event_labels` (EM_COINC or RAVEN_ALERT \
mean LVK's own search flagged an external coincidence; ADVNO means it was retracted), then \
`analyze_skymap` with positions=[{{"ra": ..., "dec": ..., "name": "<trigger id>"}}] for the \
credible level at the trigger position and, if the error radius is 30 degrees or less, \
fields=[{{"ra": ..., "dec": ..., "radius": <error radius>}}] for the GW probability inside \
the trigger's error circle.
   - No superevent in the window means no gravitational-wave candidate. It does not show \
the detectors were observing.
   - If the trigger has a name (e.g. GRB 261208A or IceCube-261123A), \
`search_gcn_circulars` with it finds follow-up reports; read the key ones with \
`get_gcn_circular`.
4. Open data: `list_observing_runs` with gps=<trigger GPS>. GWOSC releases strain in blocks \
about 18 months after it is taken, so for these recent triggers expect it is not public \
yet. Then say the open-data targeted search cannot run yet and give the command for later, \
from the gw-open-data-analysis skill:
   `python scripts/targeted_search.py --gps <GPS> --fetch H1 L1 --label "<trigger id>" \
--out <trigger id>_search --ra <RA> --dec <Dec> --sky-error <error radius>`
   If a released run does cover the time, `check_data_availability` and follow that \
skill's targeted-search steps instead.

Report a table (trigger, time, position and error, nearest superevent and offset in \
seconds, inside the window or not), then a short paragraph per trigger you followed up: \
whether a merger is a plausible source for this kind of trigger, the GraceDB result with \
labels and sky-map overlap, and the open-data status with the command. Never call a time \
coincidence a detection; say what would confirm it."""
