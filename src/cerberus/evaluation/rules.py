"""The design's "rules only" scoring variant (added in milestone 7, for comparison only).

A fixed count of simple rule hits per window, with nothing fitted. The rule cut-offs
below were written down before this variant was scored on any LANL day, and are not
tuned. As with the other variants, only the alert threshold is chosen on validation
days for 95% event recall. The rules never feed the alerts the pipeline writes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# (name, column, cut-off): the rule fires when the window's value is above the cut-off.
RULES: tuple[tuple[str, str, float], ...] = (
    ("new destination host", "n_new_dst_hosts", 0),
    ("new source host", "n_new_src_hosts", 0),
    ("failed logons", "n_failure", 0),
    ("mostly off hours", "off_hours_ratio", 0.5),
    ("rare event type", "n_rare_event_types", 0),
    ("rare process", "n_rare_processes", 0),
    ("many destinations (> 3)", "n_dst_hosts", 3),
)
RULE_COLUMNS = tuple(c for _, c, _ in RULES)


def rules_score(windows: pd.DataFrame) -> np.ndarray:
    """Number of rules that fire per window (0..len(RULES))."""
    hits = [(windows[col].to_numpy(dtype=float) > cut) for _, col, cut in RULES]
    return np.sum(hits, axis=0).astype(float)
