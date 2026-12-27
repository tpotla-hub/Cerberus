# Hand-read sample of LANL "false positives"

**AI-reviewed (Claude, 2026-12-27), not Tanmai's reading.** No analyst has checked these
notes. They are hypotheses for a reviewer, not labels, and nothing in the pipeline was
changed because of them.

**Question** (from the design): are the highest-scoring alerts that hold no red-team
event really benign, or is some of it red-team activity the labels miss?

**Sample:** the 15 highest-scoring LANL incidents on test days (12..29) that hold no
red-team event, ordered by maximum anomaly score (all 0.996–1.000). User and host names
are LANL's own anonymized IDs.

**How I read them:** per incident I compared events, distinct source and destination
hosts, logon and auth types, failures and top features with the user's history before
the incident. I also checked whether each one touched any of the four hosts every
labeled red-team event comes from (C17693, C18025, C19932, C22409).

## What I found

| Group | Incidents | What they look like | Reading |
|---|---|---|---|
| A. Accounts the red team also used | I17887 (U636), I12398 (U342), I20571 (U78), I09480 (U207), I07298 (U1106) | Broad activity: 20–134 source and destination hosts in a few hours, interactive, remote-interactive and unlock logons, some failures. U636 reached 134 destinations in 3 windows after only 50 distinct destinations in all its earlier history | **Undetermined.** All five users appear in the red-team file, but at other times (2 to 12 labeled events each, days 2–27), and none of these incidents touches a red-team source host. They could be the account owners' own work (the breadth would fit an admin or helpdesk account) or unlabeled attacker use of stolen credentials. The labels can't settle it. The strongest candidate is I17887. |
| B. Failed Kerberos TGT bursts | I09894, I08862, I07429, I07403, I20272, I13379 | 4–53 events, **every one a failed TGT request** with unknown (`?`) domain, auth type and logon type, on 2–5 hosts within an hour. Most of these users have no earlier events | **Most likely benign noise**: stale or mistyped credentials, or a service retrying with a bad password. Password spraying would be the attack reading, but each burst is one user on a few hosts, not many users. They score at the top because the failure features (n_failure, failure_ratio) saturate for a user with no history. |
| C. Busy users with some new hosts | I11277 (U289), I14780 (U4650), I18387 (U6555), I07283 (U11054) | 15–520 events, new source and destination hosts, a few failures (2–13), mostly network logons | **Most likely benign**: ordinary breadth spikes for users with thin history. I14780 has 25 destinations in one hour against 24 in all its earlier history, which is unusual but not clearly hostile. |

## Takeaways

1. **At least a third of the top "false positives" are red-team accounts** (5/15). The
   window-level label only marks events that match a red-team row exactly. A user's
   other activity during a compromise therefore counts as a false positive, so the
   measured precision is probably a lower bound. A per-user label (any window of a
   red-team user within N days) would test this. It would be a new evaluation rule and
   would need Tanmai's decision.
2. **Failed TGT bursts from users with no history are the clearest noise** (6/15, plus
   I07283, which mixes failures with logons). A rule that groups them, or a cap on failure z-scores for users on
   the global baseline, could remove them. Any such change has to be decided on validation
   days, not on this test-day sample.
3. Nothing here shows activity from the red team's own source hosts that the labels
   missed.
