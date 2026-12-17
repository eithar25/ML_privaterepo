"""Independent, evidence-first leakage investigation for H2 (classification / regression / clustering).

Why this module exists: the config's `leakage_register` and every task feature list are DECISIONS, and a decision is not
evidence. This module never reads `leakage_register`, `tasks.*.numeric` or `tasks.*.categorical`. It takes the 31 source
columns (plus a small set of documented diagnostics) and produces its own verdict for every column in every task from
three independent kinds of evidence:

  1. STRUCTURAL  - a fact in the data that makes the column unusable regardless of any model (a crosstab that is 1:1 with
                   the label, a column that is zero for one whole class, a counter that is logically impossible).
  2. ASSOCIATION - a chronological hold-out score for the column alone, and its one-column addition to a neutral
                   booking-time reference set (how much it is worth, and in which direction).
  3. PROVENANCE  - when the column is recorded in the booking lifetime (creation / later / outcome). This is documented
                   reasoning, not a statistical result, so it can only ever produce "unverified", never "proven leak".

Verdicts, strongest first:
  target                    the task's own label (IsCanceled for classification, ADR for regression, none for clustering)
  outcome_derived           proven from the data to carry the outcome: the status column is the label restated, the
                            status date and the gap from arrival are computed from it, the raw previous-cancellation
                            counter is logically impossible without it
  post_booking_suspected    the value exists only in one class (parking spaces never positive for canceled bookings,
                            the assigned room differs for 14.7% of stays vs 1.3% of cancellations). That is strong
                            structural asymmetry, NOT proof of when the field was recorded, so it is called suspected
  quality                   a data defect (wrong week, 95% missing identifier), not a leakage question
  unverified                the timing or the snapshot cannot be settled from this file: recorded after creation, or
                            stored as a single value with no version history (deposit term, ADR, history counters)
  legitimate                booking-time column, no structural flag, contribution measured and ordinary

The test set is never read: everything runs on train + validation.
"""
import numpy as np
import pandas as pd

from src.features.builders import feature_lists, source_lineage

TASKS = ("classification", "regression", "clustering")
# Verdicts that make a column unusable as an input. "unverified" is a separate, documented assumption.
CONDEMNED = ("target", "outcome_derived", "post_booking_suspected", "quality")
#target: the task's own label.
#outcome_derived: structurally proven to carry the outcome.
#post_booking_suspected: asymmetric between classes, but the recording time is not proven.
#quality: a data defect.
#unverified: the timing can't be settled from this file.
#legitimate: booking-time column with no flag.
LABELS = {"classification": "IsCanceled", "regression": "ADR", "clustering": None}

#known when the booking is made
#Any column not in creation is automatically at best unverified
CREATION = {
    "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber", "ArrivalDateDayOfMonth",
    "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies", "Meal", "Country",
    "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "PreviousCancellations",
    "PreviousBookingsNotCanceled", "ReservedRoomType", "DepositType", "Agent", "Company", "CustomerType",
}
#filled in or changed after creation
LIFETIME = {"BookingChanges", "DaysInWaitingList", "TotalOfSpecialRequests", "ADR", "RequiredCarParkingSpaces"}
#exists only because the outcome happened
OUTCOME = {"IsCanceled", "AssignedRoomType", "ReservationStatus", "ReservationStatusDate"}

# Diagnostics built for the audit only; they never enter feature construction.
DIAGNOSTICS = ("RoomMismatch", "StatusDaysFromArrival", "LifeDays")
# Columns that come from the same PMS history snapshot as the contaminated PreviousCancellations counter. If one of
# them is structurally condemned, the whole family loses its claim to be a point-in-time snapshot.
SNAPSHOT_FAMILY = ("IsRepeatedGuest", "PreviousBookingsNotCanceled", "PreviousCancellations", "PreviousCancellationsAdj")
# Columns whose stored value could have been written or updated after creation and for which H2 keeps no version
# history, so the snapshot cannot be shown to be the original one (DepositType: the original policy or a later
# forfeiture; the file cannot tell them apart).
UNVERIFIABLE_SNAPSHOT = ("DepositType",)


def add_diagnostics(frame):
    """Evidence frame: derived audit columns, never passed to feature construction."""
    out = frame.copy()
    out["RoomMismatch"] = out.ReservedRoomType.ne(out.AssignedRoomType).astype(int)
    out["StatusDaysFromArrival"] = (out.StatusDate - out.ArrivalDate).dt.days
    out["LifeDays"] = np.where(out.IsCanceled.eq(1), out.LeadTime + out.StatusDaysFromArrival, out.LeadTime)
    return out

#it returns the stage of the booking lifecycle at which that column's value becomes known.
def lifecycle_of(column):
    for stage, cols in (("creation", CREATION), ("lifetime", LIFETIME), ("outcome", OUTCOME)):
        if column in cols:
            return stage
    return "diagnostic"


def candidates(source_cols):
    """Every source column plus the audit diagnostics. No config list is consulted."""
    return list(source_cols) + [c for c in DIAGNOSTICS if c not in source_cols]


def _label(frame):
    return frame["IsCanceled"].astype(int)


def _crosstab_purity(frame, col):
    """1.0 means every level of `col` belongs to exactly one class of IsCanceled."""
    ct = pd.crosstab(frame[col].astype(str), frame["IsCanceled"])
    if ct.shape[0] < 2 or ct.shape[1] < 2:
        return 1.0 if ct.shape[0] < 2 else np.nan
    pure = (ct.div(ct.sum(axis=1), axis=0).max(axis=1) == 1.0).mean()
    return float(pure)


def structural(frame, col, task):
    """Data facts that settle the column without any model. Returns (flag, name, detail)."""
    y = _label(frame)
    s = frame[col]
    numeric = pd.api.types.is_numeric_dtype(s) and col != "IsCanceled"
    if col == LABELS.get(task):
        return True, "task label", f"the {task} target itself ({col})"
    if col == "ReservationStatus":
        return True, "reproduces the label", f"status and IsCanceled agree on {(s.eq('Canceled') | s.eq('No-Show')).eq(y.eq(1)).mean():.4f} of rows"
    if col in ("ReservationStatusDate", "StatusDaysFromArrival", "LifeDays"):
        gap = frame["StatusDaysFromArrival"] if col != "StatusDaysFromArrival" else s
        if col == "ReservationStatusDate":
            gap = frame["StatusDaysFromArrival"]
        sep = bool((gap[y.eq(1)].max() <= 0) and (gap[y.eq(0)].min() >= 0))
        return True, "sign separates the classes", f"gap<=0 for canceled, gap>=0 for non-canceled: {sep} (status date minus arrival date)"
    if numeric:
        pos = s > 0
        if pos.any() and (~pos).any():
            n0, n1 = int((pos & y.eq(0)).sum()), int((pos & y.eq(1)).sum())
            if (n0 == 0) != (n1 == 0) and max(n0, n1) >= 50:
                only = "non-canceled" if n0 > 0 else "canceled"
                return True, "value only recorded for one class", f"{max(n0, n1):,} positive rows, all of them {only}; no positive row exists in the other class"
        lo0, hi0, lo1, hi1 = s[y.eq(0)].min(), s[y.eq(0)].max(), s[y.eq(1)].min(), s[y.eq(1)].max()
        if pd.notna(lo0) and (hi0 < lo1 or hi1 < lo0):
            return True, "perfect numeric separation", f"ranges do not overlap: non-canceled [{lo0}, {hi0}], canceled [{lo1}, {hi1}]"
    else:
        pure = _crosstab_purity(frame, col)
        if pd.notna(pure) and pure >= 0.999:
            return True, "crosstab is 1:1 with the label", "every level of this column belongs to a single IsCanceled class"
    if col == "PreviousCancellations":
        bad = (s > 0) & (frame.IsRepeatedGuest == 0)
        if bad.sum() >= 50 and y[bad].mean() >= .99:
            return True, "logically impossible history", f"{int(bad.sum()):,} rows with prior cancellations for a guest flagged as not repeated, {y[bad].mean():.3f} of them canceled"
    if col in ("AssignedRoomType", "RoomMismatch"):
        mm = frame["RoomMismatch"] if col == "RoomMismatch" else frame.ReservedRoomType.ne(s).astype(int)
        r0, r1 = float(mm[y.eq(0)].mean()), float(mm[y.eq(1)].mean())
        if r0 >= .05 and r0 >= 5 * max(r1, 1e-9):
            return True, "recorded only for arrivals", f"differs from the reserved room for {r0:.3f} of non-canceled rows but {r1:.4f} of canceled rows"
    if col == "ArrivalDateWeekNumber":
        iso = frame.ArrivalDate.dt.isocalendar().week.astype(int)
        bad = float((iso.ne(s.astype(int))).mean())
        if bad > .2:
            return True, "data defect", f"disagrees with the ISO week of the arrival date on {bad:.1%} of rows"
    if col == "Company":
        miss = float(s.isna().mean())
        if miss > .9:
            return True, "data defect", f"missing for {miss:.1%} of rows; only the has-company flag is usable"
    return False, "", ""


def _reference_columns(source_cols, flags):
    """Neutral booking-time reference: creation-lifecycle columns that no structural test condemned.
    It is derived from evidence + documented provenance only (never from config feature lists)."""
    return [c for c in source_cols if lifecycle_of(c) == "creation" and not flags.get(c, (False,))[0]]


def _fit_score(task, cfg, tr, va, num, cat, iters, seed):
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
    from sklearn.metrics import mean_absolute_error, r2_score, roc_auc_score
    from sklearn.pipeline import Pipeline
    from src.preprocessing.pipelines import make_preprocessor

    cols = list(num) + list(cat)
    tgt = cfg["tasks"][task]["target"]
    if tgt in cols:
        raise ValueError(f"{tgt} is the {task} label and can never be an input, even here")
    model = (HistGradientBoostingClassifier(max_iter=iters, early_stopping=False, random_state=seed)
             if task == "classification" else
             HistGradientBoostingRegressor(max_iter=iters, early_stopping=False, random_state=seed))
    pipe = Pipeline([("pre", make_preprocessor(num, cat, cfg, False, task=None)), ("m", model)])
    pipe.fit(tr[cols], tr[tgt])
    if task == "classification":
        return float(roc_auc_score(va[tgt], pipe.predict_proba(va[cols])[:, 1]))
    p = pipe.predict(va[cols])
    return float(r2_score(va[tgt], p))


def _split(ctx, task, cap, seed):
    sp = ctx.splits[task]
    tr, va = sp.train, sp.val
    if cap and len(tr) > cap:
        tr = tr.sample(cap, random_state=seed).sort_index()
    if cap and len(va) > cap // 2:
        va = va.sample(cap // 2, random_state=seed).sort_index()
    return add_diagnostics(tr), add_diagnostics(va)


def feature_evidence(ctx, cfg, task, quick=False, iters=None, cap=None, delta_threshold=None):
    """One row per candidate column for one task. Candidates come from the source columns, not from config."""
    seed = cfg["project"]["seed"]
    iters = iters or (60 if quick else 140)
    cap = cap if cap is not None else (12000 if quick else 0)
    delta_threshold = cfg.get("evidence", {}).get("delta_threshold", {}).get(task, .003)
    metric_name = "AUC" if task == "classification" else "R2"
    tr, va = _split(ctx, task, cap, seed)
    tr, va = tr[tr.TotalGuests > 0], va[va.TotalGuests > 0]
    cols = candidates(ctx.source_cols)
    flags = {c: structural(tr, c, task) for c in cols}
    ref = _reference_columns(ctx.source_cols, flags)
    ref = [c for c in ref if c not in (LABELS[task],) + SNAPSHOT_FAMILY]
    ref_num = [c for c in ref if pd.api.types.is_numeric_dtype(tr[c])]
    ref_cat = [c for c in ref if c not in ref_num]
    base = _fit_score(task, cfg, tr, va, ref_num, ref_cat, iters, seed)
    rows = []
    for c in cols:
        numeric = pd.api.types.is_numeric_dtype(tr[c]) and c != "IsCanceled"
        try:
            alone = _fit_score(task, cfg, tr, va, [] if not numeric else [c], [] if numeric else [c], iters, seed)
        except Exception as exc:                                   # a column that cannot be modelled at all
            alone = np.nan
        if c in ref:
            delta = np.nan
        else:
            try:
                delta = _fit_score(task, cfg, tr, va, ref_num + ([] if not numeric else [c]),
                                   ref_cat + ([] if numeric else [c]), iters, seed) - base
            except Exception:
                delta = np.nan
        flag, name, detail = flags[c]
        if not flag and c in SNAPSHOT_FAMILY and any(n == "logically impossible history" for _, n, _ in flags.values()):
            flag, name, detail = True, "shares the contaminated history snapshot", "the same snapshot produced a counter that is logically impossible, so it is not a point-in-time snapshot"
        role = ("target" if c == LABELS[task] else
                "other task label" if c in (LABELS["classification"], LABELS["regression"]) else "candidate")
        stage = lifecycle_of(c)
        if role == "target":
            verdict, tier = "target", "the task's own label"
        elif name in ("reproduces the label", "sign separates the classes", "perfect numeric separation",
                      "crosstab is 1:1 with the label", "logically impossible history"):
            verdict, tier = "outcome_derived", "proven from data"
        elif name == "data defect":
            verdict, tier = "quality", "proven from data"
        elif name in ("value only recorded for one class", "recorded only for arrivals"):
            verdict, tier = "post_booking_suspected", "structural asymmetry, recording time not proven"
        elif name == "shares the contaminated history snapshot":
            verdict, tier = "unverified", "provenance"
        elif flag:
            verdict, tier = "post_booking_suspected", "structural asymmetry, recording time not proven"
        elif stage in ("lifetime", "outcome") or c in UNVERIFIABLE_SNAPSHOT:
            verdict, tier = "unverified", "provenance"
        else:
            verdict, tier = "legitimate", "association only"
        rows.append({"task": task, "column": c, "label_role": role, "lifecycle": stage,
                     f"single_feature_{metric_name}": round(alone, 4) if pd.notna(alone) else np.nan,
                     "reference_metric": round(base, 4),
                     f"delta_{metric_name}_when_added": round(delta, 4) if pd.notna(delta) else np.nan,
                     "structural_flag": name, "structural_detail": detail,
                     "verdict": verdict, "evidence_tier": tier})
    out = pd.DataFrame(rows)
    out["used_in_config"] = [bool(set([c]) & set(sum(feature_lists(cfg, task), []))) for c in out.column]
    worth = out[f"delta_{metric_name}_when_added"].fillna(-1) >= delta_threshold
    worth |= out[f"single_feature_{metric_name}"].fillna(0) >= (.55 if task == "classification" else .05)
    out["config_conflict"] = [
        ("config uses a column the evidence condemns" if (u and v in CONDEMNED) else
         "config uses a column whose timing is unverified" if (u and v == "unverified") else
         "config excludes a column the evidence finds useful and legitimate" if ((not u) and v == "legitimate" and w) else "")
        for u, v, w in zip(out.used_in_config, out.verdict, worth)]
    return out.sort_values([f"delta_{metric_name}_when_added", f"single_feature_{metric_name}"],
                           ascending=False, na_position="last").reset_index(drop=True)


def clustering_evidence(ctx, cfg, quick=False, k=None, cap=None):
    """No label exists here, so the evidence is (a) structural tests and (b) how much the segments move when a column
    joins the neutral reference set, plus (c) how strongly each column is coupled to the two supervised outcomes."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score, roc_auc_score, r2_score, silhouette_score
    from src.preprocessing.pipelines import make_preprocessor

    seed = cfg["project"]["seed"]
    k = k or cfg["tasks"]["clustering"].get("baseline_k", 8)
    d = add_diagnostics(ctx.d[ctx.d.ArrivalDate < pd.Timestamp(cfg["split"]["test_start"])])
    full = d.copy()
    d = d.sample(min(len(d), 1800 if quick else 9000), random_state=seed).sort_index()
    cols = candidates(ctx.source_cols)
    flags = {c: structural(full, c, "clustering") for c in cols}   # structural facts on every pre-test row, not the sample
    if any(n == "logically impossible history" for _, n, _ in flags.values()):
        for c in SNAPSHOT_FAMILY:
            if c in flags and not flags[c][0]:
                flags[c] = (True, "shares the contaminated history snapshot",
                            "the same snapshot produced a counter that is logically impossible, so it is not a point-in-time snapshot")
    # Distance-based reference: creation columns, no history snapshot, and no identifier with more than 40 levels
    # (a 166-level one-hot would dominate the distance and make the comparison meaningless).
    ref = [c for c in _reference_columns(ctx.source_cols, flags)
           if c not in SNAPSHOT_FAMILY and d[c].nunique() <= 40]

    def fit(n, c):
        # guard=False on purpose: the audit must be able to test columns the config excludes.
        X = make_preprocessor(n, c, cfg, True, guard=False).fit_transform(d[n + c])
        m = KMeans(n_clusters=k, n_init=8, random_state=seed).fit(X)
        return m.labels_, silhouette_score(X, m.labels_, sample_size=min(1800, len(X)), random_state=seed)

    ref_num = [c for c in ref if pd.api.types.is_numeric_dtype(d[c])]
    base_labels, base_sil = fit(ref_num, [c for c in ref if c not in ref_num])
    rows = []
    for c in cols:
        numeric = pd.api.types.is_numeric_dtype(d[c]) and c != "IsCanceled"
        add_num = [c] if (numeric and c not in ref) else []
        add_cat = [c] if ((not numeric) and c not in ref) else []
        labels, sil = fit(ref_num + add_num, [x for x in ref if x not in ref_num] + add_cat)
        flag, name, detail = flags[c]
        stage = lifecycle_of(c)
        if c == LABELS["classification"]:
            verdict = "outcome_derived"      # the cancellation outcome would define segments by their own result
        elif name in ("reproduces the label", "sign separates the classes", "perfect numeric separation",
                      "crosstab is 1:1 with the label", "logically impossible history"):
            verdict = "outcome_derived"
        elif flag and name == "data defect":
            verdict = "quality"
        elif name == "shares the contaminated history snapshot":
            verdict = "unverified"
        elif flag:
            verdict = "post_booking_suspected"
        elif stage != "creation" or c in UNVERIFIABLE_SNAPSHOT or c in ("PreviousBookingsNotCanceled",
                                                                        "PreviousCancellationsAdj"):
            verdict = "unverified"
        else:
            verdict = "legitimate"
        rows.append({"task": "clustering", "column": c, "lifecycle": stage, "structural_flag": name,
                     "structural_detail": detail,
                     "adjusted_rand_vs_reference": round(adjusted_rand_score(base_labels, labels), 4),
                     "silhouette_with_column": round(sil, 4), "silhouette_reference": round(base_sil, 4),
                     "coupling_with_IsCanceled_AUC": round(float(roc_auc_score(d.IsCanceled, d[c].astype(float))), 4)
                     if numeric else np.nan,
                     "coupling_with_ADR_R2": round(float(r2_score(d.ADR, d[c].astype(float))), 4) if numeric else np.nan,
                     "verdict": verdict,
                     "evidence_tier": ("proven from data" if verdict in ("outcome_derived", "quality")
                                       else "structural asymmetry, recording time not proven"
                                       if verdict == "post_booking_suspected"
                                       else "provenance" if verdict == "unverified" else "association only")})
    out = pd.DataFrame(rows)
    out["used_in_config"] = [bool(set([c]) & set(sum(feature_lists(cfg, "clustering"), []))) for c in out.column]
    # For clustering only "uses something condemned" or "uses something unverified" is a real conflict: leaving a
    # legitimate column out of a distance metric is a selection choice, not a leakage question.
    out["config_conflict"] = [
        ("config uses a column the evidence condemns" if (u and v in CONDEMNED) else
         "config uses a column whose timing is unverified" if (u and v == "unverified") else "")
        for u, v in zip(out.used_in_config, out.verdict)]
    return out.sort_values("adjusted_rand_vs_reference").reset_index(drop=True)


def verdict_summary(evidence):
    """One row per column, one verdict column per task, plus the evidence tier that decided it."""
    parts = []
    for task, frame in evidence.items():
        f = frame[["column", "verdict", "evidence_tier", "structural_flag"]].copy()
        f = f.rename(columns={"verdict": task, "evidence_tier": f"{task}_tier",
                              "structural_flag": f"{task}_structural"})
        parts.append(f.set_index("column"))
    out = pd.concat(parts, axis=1)
    order = {"target": 0, "outcome_derived": 1, "post_booking_suspected": 2, "quality": 3, "unverified": 4,
             "legitimate": 5}
    worst = out[list(TASKS)].apply(lambda r: min(order.get(v, 9) for v in r), axis=1)
    return out.assign(worst_verdict=worst).sort_values(["worst_verdict"]).drop(columns="worst_verdict").reset_index()


def plot_evidence(evidence, cfg, summary):
    import matplotlib.pyplot as plt
    from src.common import save_fig

    for task in ("classification", "regression"):
        f = evidence[task].copy()
        metric = "single_feature_AUC" if task == "classification" else "single_feature_R2"
        f = f[f[metric].notna()].head(18)[::-1]
        fig, ax = plt.subplots(figsize=(9, 6.2), layout="constrained")
        colors = {"target": "#7a1f1f", "outcome_derived": "#bf552f", "post_booking_suspected": "#d98b3a",
                  "quality": "#8a6d3b", "unverified": "#c9a227", "legitimate": "#276e87"}
        ax.barh(np.arange(len(f)), f[metric], color=[colors.get(v, "#888") for v in f.verdict])
        ax.set_yticks(np.arange(len(f)), [f"{c}" for c in f.column], fontsize=8)
        ax.axvline(.5 if task == "classification" else 0, ls="--", lw=1, color="#555")
        ax.set(title=f"Evidence per column | {task} | single-column chronological hold-out", xlabel=metric)
        save_fig(fig, cfg, f"evidence_scan_{task}")

        g = evidence[task].copy()
        dcol = f"delta_{'AUC' if task == 'classification' else 'R2'}_when_added"
        g = g[g[dcol].notna()].sort_values(dcol).head(18)
        fig, ax = plt.subplots(figsize=(9, 6.2), layout="constrained")
        ax.barh(np.arange(len(g)), g[dcol], color=[colors.get(v, "#888") for v in g.verdict])
        ax.set_yticks(np.arange(len(g)), g.column, fontsize=8)
        ax.axvline(0, lw=1, color="#555")
        ax.set(title=f"Evidence per column | {task} | gain when added to the neutral reference set", xlabel=dcol)
        save_fig(fig, cfg, f"evidence_ablation_{task}")

    c = evidence["clustering"].head(18)
    fig, ax = plt.subplots(figsize=(9, 6.2), layout="constrained")
    ax.barh(np.arange(len(c)), 1 - c.adjusted_rand_vs_reference, color=[colors.get(v, "#888") for v in c.verdict])
    ax.set_yticks(np.arange(len(c)), c.column, fontsize=8)
    ax.set(title="Clustering evidence | how far the segments move when the column joins the reference set",
           xlabel="1 - adjusted Rand index vs reference (bigger = segments depend on this column)")
    save_fig(fig, cfg, "evidence_cluster_sensitivity")

    fig, ax = plt.subplots(figsize=(8.6, 11), layout="constrained")
    codes = {"target": 5, "outcome_derived": 4, "post_booking_suspected": 3, "quality": 2, "unverified": 1,
             "legitimate": 0}
    m = summary[list(TASKS)].map(lambda v: codes.get(v, np.nan)).values if hasattr(summary, "map") \
        else summary[list(TASKS)].applymap(lambda v: codes.get(v, np.nan)).values
    im = ax.imshow(m, cmap="RdYlGn_r", aspect="auto", vmin=0, vmax=5, interpolation="nearest")
    ax.set_xticks(range(len(TASKS)), TASKS, fontsize=9)
    ax.set_yticks(range(len(summary)), summary.column, fontsize=7)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            ax.text(j, i, summary[list(TASKS)].values[i, j], ha="center", va="center", fontsize=7.5)
    fig.colorbar(im, ax=ax, ticks=[0, 1, 2, 3, 4, 5],
                 label="legitimate -> unverified -> post-booking (suspected) -> quality -> outcome-derived -> target")
    ax.set(title="Independent verdict per column and task")
    save_fig(fig, cfg, "evidence_verdict_matrix")


def run_independent(ctx, cfg, quick=False):
    """Run the independent investigation, write the evidence tables, and report config conflicts. No config change."""
    from src.common import save_table

    evidence = {task: feature_evidence(ctx, cfg, task, quick=quick) for task in ("classification", "regression")}
    evidence["clustering"] = clustering_evidence(ctx, cfg, quick=quick)
    summary = verdict_summary(evidence)
    for task, frame in evidence.items():
        save_table(frame, cfg, f"evidence_features_{task}", index=False)
    save_table(summary, cfg, "evidence_verdict_summary", index=False)
    conflicts = pd.concat([f[f.config_conflict.ne("")].assign(task=task) for task, f in evidence.items()], ignore_index=True)
    save_table(conflicts, cfg, "evidence_config_conflicts", index=False)
    plot_evidence(evidence, cfg, summary)
    for task, frame in evidence.items():
        print(f"  [evidence] {task}: " + ", ".join(f"{v}={int((frame.verdict == v).sum())}"
                                                   for v in ("target", "outcome_derived", "post_booking_suspected",
                                                             "quality", "unverified", "legitimate")), flush=True)
    if len(conflicts):
        print(conflicts[["task", "column", "verdict", "config_conflict"]].to_string(index=False), flush=True)
    else:
        print("  [evidence] config and evidence agree on every column", flush=True)
    return {"evidence": evidence, "summary": summary, "conflicts": conflicts}
