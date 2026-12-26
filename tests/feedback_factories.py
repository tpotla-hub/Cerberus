"""A tiny LANL-like world for feedback-loop tests: history days, validation and test incidents.

Days (validation = 7..11, test = 12+, as in config):

* alice: alice->H1 on days 1 and 2, alice->H2 on day 3 (history).
  Validation incident day 8 (alice->H1 only: known admin task with min_days 2).
  Test incidents day 13 (alice->H1 only: suppressible) and day 14 (H1 + H9: not).
* bob: validation incident day 9 on a never-seen host (noise).
* carol: carol->H1 on day 1 only; validation incident day 10 on H1 (noise: 1 earlier day).
* eve: red team. Validation incident day 9 and test incident day 13 (labeled events).
* dave: test incident day 15 (other).
* frank: an incident spanning days 11 -> 12 (the boundary; in neither sample).
"""

from __future__ import annotations

from datetime import timedelta

import duckdb

from cerberus.scoring.alerts import build_alerts, write_results
from tests.agent_factories import agent_db, window
from tests.factories import T0, event

DAY, HOUR = 86400, 3600


def ev(user: str, dst: str, day: int, hour: int, i: int = 0, label: bool = False) -> dict:
    return event(user=user, dst_host=dst, t=day * DAY + hour * HOUR + i, label=label)


def _split(day: int) -> str:
    return "baseline" if day < 7 else "validation" if day <= 11 else "test"


def lanl_world() -> tuple[duckdb.DuckDBPyConnection, dict[str, str]]:
    """(connection, name -> incident_id) with windows, alerts and incidents written."""
    history = [ev("alice", "H1", 1, 9), ev("alice", "H1", 2, 9), ev("alice", "H2", 3, 9)]
    history += [ev("carol", "H1", 1, 9)]
    groups = {
        "alice_val": [ev("alice", "H1", 8, 10, i) for i in range(3)],
        "bob_val": [ev("bob", "H5", 9, 10, i) for i in range(2)],
        "carol_val": [ev("carol", "H1", 10, 10, i) for i in range(2)],
        "eve_val": [ev("eve", "H7", 9, 12, i, label=True) for i in range(2)],
        "alice_test": [ev("alice", "H1", 13, 10, i) for i in range(2)],
        "alice_mixed": [ev("alice", "H1", 14, 10), ev("alice", "H9", 14, 10, 1)],
        "eve_test": [ev("eve", "H7", 13, 12, 0, label=True)],
        "dave_test": [ev("dave", "H3", 15, 10, i) for i in range(2)],
        "frank_a": [ev("frank", "H4", 11, 23)],
        "frank_b": [ev("frank", "H4", 12, 0)],
    }
    wins = []
    for name, evs in groups.items():
        start = evs[0]["timestamp"].replace(minute=0, second=0)
        day = (start - T0).days
        wins.append(
            window(
                window_id=f"lanl:{name}",
                source="lanl",
                dataset_id=None,
                user=evs[0]["user"],
                window_start=start,
                window_end=start + timedelta(hours=1),
                split=_split(day),
                event_ids=[e["event_id"] for e in evs],
                n_events=len(evs),
                n_labeled=sum(e["label"] for e in evs),
                technique_ids=[],
                anomaly_score=0.9,
                top_features=["n_events", "n_dst_hosts"],  # arrays come back from DuckDB
            )
        )
    # A quiet validation window per user so threshold sweeps see non-alerted windows too.
    wins.append(
        window(
            window_id="lanl:quiet",
            source="lanl",
            dataset_id=None,
            user="zed",
            window_start=T0 + timedelta(days=8),
            window_end=T0 + timedelta(days=8, hours=1),
            split="validation",
            n_labeled=0,
            technique_ids=[],
            anomaly_score=0.1,
        )
    )
    con = agent_db(history + [e for evs in groups.values() for e in evs], wins)
    scored = con.execute("SELECT * FROM windows").df()
    alerts, incidents = build_alerts(scored, 0.5, 3600, 1)
    write_results(con, "lanl", {"alerts": alerts, "incidents": incidents})
    ids = {}
    for name in groups:
        (inc,) = con.execute(
            "SELECT incident_id FROM alerts WHERE window_id = ?", [f"lanl:{name}"]
        ).fetchall()[0]
        ids[name] = inc
    return con, ids
