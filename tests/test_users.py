from cerberus.features.users import resolution_counts, resolve_users
from tests.factories import event, events_db

DS = "SDWIN-1"


def _otrf(**kw):
    return event(source="otrf", dataset_id=DS, dst_host="WKS5", **kw)


def _resolved(con):
    resolve_users(con)
    rows = con.execute(
        "SELECT event_id, user, user_origin FROM events_resolved ORDER BY event_id"
    ).fetchall()
    return {eid: (user, origin) for eid, user, origin in rows}


def test_backfills_user_from_process_create_guid():
    create = _otrf(user="pgustavo@THESHIRE", raw={"EventID": "1", "ProcessGuid": "{AB-1}"})
    registry = _otrf(user=None, raw={"EventID": "13", "ProcessGuid": "{ab-1}"})  # case differs
    access = _otrf(user=None, raw={"EventID": "10", "SourceProcessGUID": "{ab-1}"})
    con = events_db([create, registry, access])
    got = _resolved(con)
    assert got[create["event_id"]] == ("pgustavo@THESHIRE", "event")
    assert got[registry["event_id"]] == ("pgustavo@THESHIRE", "process_guid")
    assert got[access["event_id"]] == ("pgustavo@THESHIRE", "process_guid")


def test_guid_map_is_scoped_to_dataset_and_host():
    create = _otrf(user="alice@D", raw={"ProcessGuid": "{g}"})
    other_host = event(source="otrf", dataset_id=DS, dst_host="DC1", user=None,
                       raw={"ProcessGuid": "{g}"})  # fmt: skip
    other_ds = event(source="otrf", dataset_id="SDWIN-2", dst_host="WKS5", user=None,
                     raw={"ProcessGuid": "{g}"})  # fmt: skip
    con = events_db([create, other_host, other_ds])
    got = _resolved(con)
    assert got[other_host["event_id"]] == (None, None)
    assert got[other_ds["event_id"]] == (None, None)


def test_unknown_guid_and_no_guid_stay_null():
    known = _otrf(user="alice@D", raw={"ProcessGuid": "{g}"})
    unknown = _otrf(user=None, raw={"ProcessGuid": "{never-created}"})
    no_guid = _otrf(user=None, raw={"EventID": "4658"})
    con = events_db([known, unknown, no_guid])
    got = _resolved(con)
    assert got[unknown["event_id"]] == (None, None)
    assert got[no_guid["event_id"]] == (None, None)


def test_existing_users_are_never_overwritten():
    a = _otrf(user="alice@D", raw={"ProcessGuid": "{g}"})
    b = _otrf(user="alice@D", raw={"ProcessGuid": "{g}"})
    c = _otrf(user="bob@D", raw={"ProcessGuid": "{g}"})  # minority user on the same GUID
    con = events_db([a, b, c])
    got = _resolved(con)
    assert got[c["event_id"]] == ("bob@D", "event")


def test_lanl_events_pass_through_and_counts():
    lanl = event(user="U1@DOM1")
    con = events_db([lanl, _otrf(user="a@D", raw={"ProcessGuid": "{g}"}),
                     _otrf(user=None, raw={"ProcessGuid": "{g}"}), _otrf(user=None)])  # fmt: skip
    got = _resolved(con)
    assert got[lanl["event_id"]] == ("U1@DOM1", "event")
    assert resolution_counts(con) == {
        "lanl": {"event": 1},
        "otrf": {"event": 1, "none": 1, "process_guid": 1},
    }
    cols = [r[0] for r in con.execute("DESCRIBE events_resolved").fetchall()]
    assert cols[-1] == "user_origin" and "process_guid" not in cols
