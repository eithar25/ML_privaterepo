"""Tests for the independent evidence engine: candidates come from the data, verdicts come from tests, and the guard
enforces the register. Plain asserts so `python tests/run_tests.py` runs them without pytest."""
import copy
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.common import load_config                                    # noqa: E402
from src.context import build_context                                 # noqa: E402
from src.data.loader import SOURCE_COLUMNS                            # noqa: E402
from src.features.builders import assert_no_forbidden, feature_lists  # noqa: E402
from src.leakage.independent import (DIAGNOSTICS, SNAPSHOT_FAMILY, add_diagnostics, candidates,  # noqa: E402
                                     lifecycle_of, structural)

_CTX = {}


def ctx():
    if "c" not in _CTX:
        cfg = load_config()
        _CTX["c"] = (cfg, build_context(cfg))
    return _CTX["c"]


def test_candidates_are_the_source_columns_not_the_config():
    cfg, c = ctx()
    cols = candidates(c.source_cols)
    assert set(SOURCE_COLUMNS) <= set(cols) and set(DIAGNOSTICS) <= set(cols)
    assert len(cols) == len(set(cols))


def test_lifecycle_covers_every_column_once():
    for col in SOURCE_COLUMNS:
        assert lifecycle_of(col) in ("creation", "lifetime", "outcome", "diagnostic")


def test_structural_checks_fire_on_the_known_cases():
    cfg, c = ctx()
    d = add_diagnostics(c.d[c.d.ArrivalDate < pd.Timestamp(cfg["split"]["test_start"])])
    assert structural(d, "ReservationStatus", "classification")[:2] == (True, "reproduces the label")
    assert structural(d, "StatusDaysFromArrival", "classification")[0]
    assert structural(d, "RequiredCarParkingSpaces", "classification")[:2] == (True, "value only recorded for one class")
    assert structural(d, "PreviousCancellations", "classification")[:2] == (True, "logically impossible history")
    assert structural(d, "AssignedRoomType", "classification")[0]
    assert structural(d, "ArrivalDateWeekNumber", "classification")[:2] == (True, "data defect")
    assert not structural(d, "LeadTime", "classification")[0]
    assert not structural(d, "ReservedRoomType", "regression")[0]


def test_a_synthetic_label_column_is_caught():
    d = pd.DataFrame({"IsCanceled": [0] * 60 + [1] * 60, "leak": ["a"] * 60 + ["b"] * 60, "ok": np.arange(120) % 7})
    assert structural(d, "leak", "classification")[0] and not structural(d, "ok", "classification")[0]


def test_guard_uses_the_register_and_never_the_label():
    cfg, _ = ctx()
    for task in ("classification", "regression", "clustering"):
        with pytest_raises(ValueError):
            assert_no_forbidden(cfg, task, ["ReservationStatus"])
    c = copy.deepcopy(cfg)
    c["tasks"]["classification"]["numeric"].append("TotalOfSpecialRequests")
    with pytest_raises(ValueError):
        feature_lists(c, "classification")


class pytest_raises:
    """Tiny context manager so this file needs no pytest."""

    def __init__(self, exc):
        self.exc = exc

    def __enter__(self):
        return self

    def __exit__(self, t, v, tb):
        if t is None:
            raise AssertionError(f"expected {self.exc.__name__}")
        return issubclass(t, self.exc)
