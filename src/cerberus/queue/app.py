"""The analyst queue: review queued incidents and approve, override or escalate.

  uv run streamlit run src/cerberus/queue/app.py

Reads the ``verdicts``/``incidents`` tables and the label-free event views, and appends
every decision to ``decisions``. No LLM calls. The analyst never sees ground truth, the
dataset or source, or whether the policy would have auto-closed the incident.

Optional environment variables: CERBERUS_ANALYST (the name recorded with decisions) and
CERBERUS_CONFIG (another config file, e.g. for tests).
"""

from __future__ import annotations

import os
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import pandas as pd
import streamlit as st
from pydantic import ValidationError

from cerberus.agent.attack import ATTACK_FILE, AttackIndex
from cerberus.config import load_settings
from cerberus.queue import store

BUSY = "The database is busy (a scoring or agent run may hold it). Wait and retry."
VERDICT_ICON = {"malicious": "🔴", "suspicious": "🟠", "benign": "🟢", None: "⚪"}


def settings():
    path = os.environ.get("CERBERUS_CONFIG")
    return _settings(path)


@st.cache_resource
def _settings(path: str | None):
    """Cached per config path, so a different CERBERUS_CONFIG gets its own settings."""
    return load_settings(Path(path)) if path else load_settings()


def attack_index() -> AttackIndex | None:
    return _attack_index(str(settings().paths.attack / ATTACK_FILE))


@st.cache_resource
def _attack_index(path: str) -> AttackIndex | None:
    return AttackIndex.load(Path(path)) if Path(path).exists() else None


def evidence(incident_id: str, verdict_id: str) -> tuple[list, list, int, dict]:
    return _evidence(str(settings().paths.database), incident_id, verdict_id)


@st.cache_data(show_spinner="Loading evidence...")
def _evidence(db: str, incident_id: str, verdict_id: str) -> tuple[list, list, int, dict]:
    """Cited events, other events, event count and top-window features (cached per verdict)."""
    with store.connect(settings()) as con:
        source = store.incident_source(con, incident_id)
        item = store.queue_item(con, incident_id)
    if source is None or item is None:
        return [], [], 0, {}
    with store.connect(settings(), source) as con:
        cited, other, total = store.load_events(con, item)
        features = store.top_window_features(con, incident_id)
    return cited, other, total, features


def technique_label(tid: str) -> str:
    idx = attack_index()
    t = idx.techniques.get(tid) if idx else None
    return f"{tid} {t.name} ({', '.join(t.tactics)})" if t else tid


def queue_label(r: dict) -> str:
    conf = "" if r["confidence"] is None else f" {r['confidence']:.2f}"
    done = f" [{r['decided_action']}]" if r["decided_action"] else ""
    return f"{VERDICT_ICON.get(r['verdict'], '⚪')} {r['incident_id']}  {r['user']}{conf}{done}"


def next_incident(ids: list[str], current: str) -> str | None:
    """The incident after ``current`` in queue order; the one before it if it is last."""
    i = ids.index(current)
    if i + 1 < len(ids):
        return ids[i + 1]
    return ids[i - 1] if i > 0 else None


def events_frame(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=list(store.EVENT_COLUMNS)).drop(columns=["event_id"])


def decision_form(item: dict, next_id: str | None) -> None:
    """The decision form. After a save, the queue moves on to ``next_id``."""
    iid = item["incident_id"]
    opened = st.session_state.setdefault("opened_at", {}).setdefault(iid, datetime.now(UTC))
    st.subheader(f"Decision on {iid}")
    agent = item["verdict"]
    with st.form(f"decide-{iid}", clear_on_submit=True):
        action = st.radio(
            "Action",
            ["approve", "override", "escalate"],
            horizontal=True,
            key=f"action-{iid}",
            help="Approve keeps the agent's verdict; override picks another; escalate hands "
            "the incident on without a final verdict.",
        )
        verdict = st.selectbox(
            "Override verdict",
            ["", *[v for v in store.VERDICTS if v != agent]],
            key=f"verdict-{iid}",
        )
        reason = st.selectbox(
            "Reason code (required for override)",
            ["", *store.REASON_CODES],
            key=f"reason-{iid}",
        )
        note = st.text_area("Note (optional)", max_chars=store.NOTE_MAX, key=f"note-{iid}")
        submitted = st.form_submit_button(f"Save decision on {iid}", type="primary")
    if not submitted:
        return
    try:
        with store.connect(settings()) as con:
            d = store.record_decision(
                con,
                iid,
                action,
                opened,
                final_verdict=(verdict or None) if action == "override" else None,
                reason_code=reason or None,
                note=note,
            )
    except ValidationError as e:
        st.error("; ".join(err["msg"].removeprefix("Value error, ") for err in e.errors()))
        return
    except ValueError as e:
        st.error(str(e))
        return
    except duckdb.IOException:
        st.error(BUSY)
        return
    st.session_state["opened_at"].pop(iid, None)
    st.session_state["flash"] = (
        f"Saved {d.action} on {iid} ({d.final_verdict or 'no final verdict'}, "
        f"{d.seconds_on_alert:.0f}s)."
    )
    # Move on to the next incident in the list, never back to the top: the analyst is
    # scrolled down at the form and must not land on another incident's form unawares.
    st.session_state["goto"] = next_id
    st.rerun()


def detail(item: dict, next_id: str | None) -> None:
    st.header(f"{item['incident_id']} — {item['user']}")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Agent verdict", item["verdict"] or f"none ({item['status']})")
    c2.metric("Confidence", "-" if item["confidence"] is None else f"{item['confidence']:.2f}")
    c3.metric("Events", item["n_events"] or 0)
    c4.metric("Max anomaly", f"{item['max_anomaly_score']:.3f}")
    st.caption(
        f"{item['start']} → {item['end']} UTC · model {item['model']} · "
        f"prompt {item['prompt_version']}"
    )
    if item["decided_action"]:
        st.info(f"Already decided ({item['decided_action']}). A new decision adds a log row.")

    st.subheader("Agent rationale")
    st.text(item["reasoning"] or "(no rationale)")  # plain text: model output is untrusted
    st.subheader("ATT&CK techniques")
    techniques = item["attack_techniques"] or []
    st.text("\n".join(technique_label(t) for t in techniques) or "None mapped")
    st.subheader("Risk signals")
    st.text(", ".join(item["risk_signals"] or []) or "None")

    try:
        cited, other, total, features = evidence(item["incident_id"], item["verdict_id"])
    except duckdb.IOException:
        st.error(BUSY)
        return
    st.subheader(f"Evidence cited by the agent ({len(cited)})")
    st.dataframe(events_frame(cited), hide_index=True)
    st.subheader(f"Other events in the incident ({len(other)} of {total - len(cited)})")
    st.dataframe(events_frame(other), hide_index=True)
    if features:
        with st.expander("Top window features"):
            st.dataframe(
                pd.DataFrame([{"feature": k, "value": str(v)} for k, v in features.items()]),
                hide_index=True,
            )
    decision_form(item, next_id)


def main() -> None:
    st.set_page_config(page_title="Cerberus queue", layout="wide")
    if not settings().paths.database.exists():
        st.error(f"No database at {settings().paths.database}. Run the scoring and agent first.")
        return
    show_decided = st.sidebar.toggle("Show decided incidents")
    try:
        with store.connect(settings()) as con:
            tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
            queue = (
                store.load_queue(con, show_decided) if {"verdicts", "incidents"} <= tables else []
            )
    except duckdb.IOException:
        st.error(BUSY)
        return
    if flash := st.session_state.pop("flash", None):
        st.toast(flash, icon="✅")  # floats on screen whatever the scroll position
        st.success(flash)
    st.sidebar.title("Analyst queue")
    st.sidebar.caption(f"{len(queue)} incidents · analyst {store.default_analyst()}")
    if not queue:
        st.info("The queue is empty.")
        return
    ids = [r["incident_id"] for r in queue]
    by_id = {r["incident_id"]: r for r in queue}
    goto = st.session_state.pop("goto", None)
    if goto in by_id:
        st.session_state["selected"] = goto
    if st.session_state.get("selected") not in by_id:
        st.session_state["selected"] = ids[0]
    selected = st.sidebar.radio(
        "Incidents (riskiest first)",
        ids,
        key="selected",
        format_func=lambda i: queue_label(by_id[i]),
    )
    detail(by_id[selected], next_incident(ids, selected))


if __name__ == "__main__":  # streamlit runs the script as __main__
    main()
