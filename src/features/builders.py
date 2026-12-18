"""Deterministic, row-wise feature construction (no statistic is learned from the data)."""
import numpy as np
import pandas as pd


def add_features(df):
    d = df.copy()
    # constant, non-data-derived fills (documented in the report)
    d["Children"] = d["Children"].fillna(0)                   # 4 rows; 0 is the mode (96%)
    d["Country"] = d["Country"].fillna("Unknown")             # 24 rows -> own level
    d["Agent"] = d["Agent"].fillna("NoAgent").astype(str).str.replace(r"\.0$", "", regex=True)
    # derived features
    d["HasCompany"] = d["Company"].notna().astype(int)
    d["HasAgent"] = (d["Agent"] != "NoAgent").astype(int)     # NULL Agent = booked directly (a real state, not noise)
    # Kept for the EDA and the audit only: the raw counter is contaminated (a guest flagged as not repeated still has
    # prior cancellations, and those rows are ~100% canceled), so the repaired version is NOT a model feature either.
    d["PreviousCancellationsAdj"] = np.where(d.IsRepeatedGuest == 1, d.PreviousCancellations, 0)
    d["TotalNights"] = d.StaysInWeekendNights + d.StaysInWeekNights
    d["TotalGuests"] = d.Adults + d.Children + d.Babies
    d["HasKids"] = ((d.Children + d.Babies) > 0).astype(int)
    d["WeekendNightRatio"] = np.where(d.TotalNights > 0, d.StaysInWeekendNights / d.TotalNights.replace(0, 1), 0.0)
    d["ArrivalMonth"] = d.ArrivalDate.dt.month_name()
    d["ArrivalDOW"] = d.ArrivalDate.dt.day_name()
    d["ArrivalWeekOfYear"] = d.ArrivalDate.dt.isocalendar().week.astype(int)
    # cyclical encodings of the REAL arrival date (ArrivalDateWeekNumber is a Sunday-start counter, redundant with the
    # date: see the leakage register):
    #gets the month coordinates wrt sin and cos
    month = d.ArrivalDate.dt.month
    d["MonthSin"], d["MonthCos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)
    #/2 converts them to fractions, x2 pi converts them to angles which can describe each month later
    d["WeekSin"], d["WeekCos"] = np.sin(2 * np.pi * d.ArrivalWeekOfYear / 53), np.cos(2 * np.pi * d.ArrivalWeekOfYear / 53)
    d["BookingDate"] = d.ArrivalDate - pd.to_timedelta(d.LeadTime, unit="D")
    return d


def source_lineage(graph, column, trail=()):
    """Return the feature and its transitive dependencies; refuse cycles."""
    #what original columns does this feature come from?, needed for the leakage register
    if column in trail:
        raise ValueError(f"Cyclic feature lineage: {(*trail, column)}")
    return {column}.union(*(source_lineage(graph, parent, (*trail, column))
                           for parent in graph.get(column, [])))


def decisions(cfg):
    """column -> per-task decision from the leakage register: target / use / exclude / replaced."""
    return {r["column"]: r for r in cfg["leakage_register"]}


def assert_no_forbidden(cfg, task, columns, allow_unverified=False):
    """Build-time leakage guard, driven by the register's per-task decision (never by a hard-coded list).

    A column marked `exclude` or `target` may never be a feature, directly or through any derived feature.
    A column marked `replaced` may not be used raw; its documented replacement (e.g. HasCompany for Company) may,
    because the replacement itself is what the feature list names.
    `allow_unverified=True` (only the `unverified` sensitivity variant) admits columns the register excludes because
    their timing is unverified. Proven leaks, data defects and labels stay forbidden in every variant.
    """
    reg = decisions(cfg)
    banned = {c for c, r in reg.items() if r.get(task) in ("exclude", "target")}
    replaced = {c for c, r in reg.items() if r.get(task) == "replaced"}
    if allow_unverified:
        banned = {c for c in banned if reg[c].get("evidence") != "unverified"}
    from src.data.loader import SOURCE_COLUMNS
    graph = {**cfg["derived_features"], "is_duplicate": SOURCE_COLUMNS}
    #graph is the derived-feature map (derived_features), which says what each derived column was built from.
    bad = []
    for col in columns:
        if col in banned or col in replaced:
            bad.append(col)
            continue
        if (source_lineage(graph, col) - {col}) & banned:
        # - {col} removes the column itself, leaving only its ancestors.
        # & banned keeps only the ancestors that are banned. If any are left, the set is non-empty, which counts as true, and the feature is flagged.
            bad.append(col)
    target = cfg["tasks"][task].get("target")
    if target is not None and target in columns:
        bad = sorted(set(bad) | {target})
    if bad:
        raise ValueError(f"Leakage guard: forbidden feature(s) {sorted(set(bad))} requested for task '{task}'")


def feature_lists(cfg, task, variant="default"):
    """(numeric, categorical) feature names for a task. `variant` in {default, strict, unverified, extended}
    (config: feature_variants). Every call passes the leakage guard, so a forbidden column can never reach a pipeline
    through this function."""
    t = cfg["tasks"][task]
    num, cat = list(t["numeric"]), list(t["categorical"])
    if variant != "default":
        v = cfg["feature_variants"][task][variant]
        drop = set(v.get("drop", []))
        num = [c for c in num if c not in drop] + [c for c in v.get("add_numeric", []) if c not in num]
        cat = [c for c in cat if c not in drop] + [c for c in v.get("add_categorical", []) if c not in cat]
    assert_no_forbidden(cfg, task, num + cat, allow_unverified=(variant == "unverified"))
    return num, cat


def model_feature_lists(cfg, task, model, variant="default"):
    """(numeric, categorical) feature names for ONE named model.

    The task's default lists (or a variant) plus the model-scoped additions in `tasks.<task>.model_additions.<model>`.
    A model-scoped addition reaches exactly the model it names, so e.g. the arrival year can be given to the linear ADR
    model without changing any other model's inputs. The same leakage guard runs on the result, so an addition can never
    smuggle in a forbidden column.
    """
    # adds any features that are specific to some model like linear_regression gets the 18 shared features plus ArrivalDateYear
    #it passes through assert_no_forbidden as the specific feature didn't pass the guard before
    num, cat = feature_lists(cfg, task, variant)
    add = (cfg["tasks"][task].get("model_additions") or {}).get(model, {})
    num = num + [c for c in add.get("numeric", []) if c not in num]
    cat = cat + [c for c in add.get("categorical", []) if c not in cat]
    assert_no_forbidden(cfg, task, num + cat, allow_unverified=(variant == "unverified"))
    return num, cat


def task_frame(d, cfg, task):
    """Task-specific row filter. For regression, ADR == 0 outside 'Complementary' means a missing price."""
    if task == "regression" and cfg["tasks"]["regression"].get("drop_non_complementary_zero_adr", False):
        return d[~((d.ADR == 0) & (d.MarketSegment != "Complementary"))].reset_index(drop=True)
    return d


def used_source_columns(cfg):
    """All source columns that feed at least one feature of any task (directly or through a derived feature)."""
    derived = cfg["derived_features"]
    used = set()
    for task in ("classification", "regression", "clustering"):
        num, cat = feature_lists(cfg, task)
        for f in num + cat:
            used.update(derived.get(f, [f]))
    for task in ("classification", "regression"):
        used.add(cfg["tasks"][task]["target"])
    return used
