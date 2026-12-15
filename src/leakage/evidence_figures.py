"""Decision-evidence figures for the leakage section (one command, project outputs only).

Every column decision in config.yaml rests on one of five kinds of evidence. This module draws one figure per
kind, from the project's own data and tables, so the reasoning can be presented and re-checked:

  1. structural      a fact in the data that settles the column without any model
  2. provenance      when in the booking lifetime the value exists
  3. association     what the column scores on its own, and what it adds to a neutral booking-time reference
  4. leak cost       what adding a condemned column would be worth, and what the strict variant costs
  5. rank/drop/refit Random Forest importance, one column removed at a time, model refitted each round
     clustering      the same question with no supervised target: do the segments depend on this column

Train + validation only. The test split is never read here, matching split.test_locked.

Run:  python main.py evidence-figures [--quick] [--only structural,provenance,association,leakcost,rf,cluster,matrix]
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.lines import Line2D

from src.common import ROOT, save_fig
from src.output_layout import group_for, table_path

TASKS = ("classification", "regression", "clustering")
PALETTE = {"target": "#7a1f1f", "outcome_derived": "#bf552f", "post_booking_suspected": "#d98b3a",
           "quality": "#8a6d3b", "unverified": "#c9a227", "legitimate": "#276e87"}
CONDEMNED_VERDICTS = ("target", "outcome_derived", "post_booking_suspected", "quality")
SEVERITY = {"target": 5, "outcome_derived": 4, "post_booking_suspected": 3, "quality": 2, "unverified": 1,
            "legitimate": 0}
STAGES = {"creation": "Creation / quote", "lifetime": "During booking\n(one stored value)",
          "outcome": "Outcome / final", "diagnostic": "Audit-only\n(not an input)"}
METRIC = {"classification": "AUC", "regression": "R2"}
GROUPS = ("structural", "provenance", "association", "leakcost", "rf", "cluster", "matrix")


# --------------------------------------------------------------------------------------- shared helpers
def _tables(cfg):
    return ROOT / cfg["paths"]["outputs"] / "tables"


def _verdicts(cfg, task):
    f = _read(cfg, f"evidence_features_{task}")
    return {} if f is None else dict(zip(f.column, f.verdict))


def _read(cfg, name):
    p = table_path(name, cfg)                                 # flat folder first, then the task folder
    return pd.read_csv(p) if p is not None else None


def _bare(ax):
    ax.grid(False)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _value_column(ax, values, fmt="{:.3f}"):
    """Values in a right-hand column, so short and negative bars stay legible."""
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo, hi + (hi - lo) * .11)
    right = ax.get_xlim()[1]
    for i, v in enumerate(values):
        text = fmt.format(v)
        ax.text(right, i, "0.0000" if text in ("-0.0000", "+0.0000") else text, va="center", ha="right",
                fontsize=7.5, color="#1a1a1a")


def _value_labels(ax, bars, values, fmt="{:.3f}", pad=0.004, horizontal=True):
    for bar, v in zip(bars, values):
        if horizontal:
            ax.text(bar.get_width() + (pad if v >= 0 else -pad), bar.get_y() + bar.get_height() / 2, fmt.format(v),
                    va="center", ha="left" if v >= 0 else "right", fontsize=7.5)
        else:
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + pad, fmt.format(v), ha="center",
                    va="bottom", fontsize=7.5)


# --------------------------------------------------------------------------------- 1. structural evidence
def fig_structural(ctx, cfg):
    """The facts that settle a column with no model: label restatement, sign separation, one-class recording."""
    from src.leakage.independent import add_diagnostics

    sp = ctx.splits["classification"]
    d = add_diagnostics(pd.concat([sp.train.assign(split="train"), sp.val.assign(split="val")]))
    y = d.IsCanceled
    fig, axes = plt.subplots(2, 3, figsize=(15.2, 8.6), layout="constrained")

    # (a) ReservationStatus restates the label
    ax = axes[0, 0]
    ct = pd.crosstab(d.ReservationStatus, y).reindex(columns=[0, 1], fill_value=0)
    left = np.zeros(len(ct))
    for cls, color, name in ((0, "#276e87", "not canceled"), (1, "#bf552f", "canceled")):
        ax.barh(ct.index, ct[cls], left=left, color=color, label=name)
        left = left + ct[cls].to_numpy()
    agree = (d.ReservationStatus.isin(["Canceled", "No-Show"]).eq(y.eq(1))).mean()
    ax.set(title="ReservationStatus restates the label", xlabel="bookings",
           xlim=(0, ct.sum(axis=1).max() * 1.42))
    for i, (name, row) in enumerate(ct.iterrows()):
        ax.text(row.sum() * 1.02, i, f"n={row.sum():,}", va="center", fontsize=8)
    ax.legend(fontsize=8, loc="upper right")
    ax.text(.98, .04, f"agreement with IsCanceled = {agree:.4f}", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8.5, color="#333")
    _bare(ax)

    # (b) the sign of status date minus arrival date separates the classes
    ax = axes[0, 1]
    gap = d.StatusDaysFromArrival
    bands = pd.cut(gap, [-np.inf, -0.5, 0.5, np.inf],
                   labels=["before arrival", "on arrival day", "after arrival"])
    ct = pd.crosstab(y.map({0: "not canceled", 1: "canceled"}), bands, normalize="index")
    ct = ct.reindex(["not canceled", "canceled"]) * 100
    left = np.zeros(len(ct))
    for col, color in zip(ct.columns, ("#bf552f", "#9a9a9a", "#276e87")):
        ax.barh(ct.index, ct[col], left=left, color=color, label=str(col), height=.55)
        for i, v in enumerate(ct[col].to_numpy()):
            if v >= 8:
                ax.text(left[i] + v / 2, i, f"{v:.0f}%", ha="center", va="center", fontsize=8.5,
                        color="white" if color != "#9a9a9a" else "#1a1a1a")
        left = left + ct[col].to_numpy()
    ax.set(title="Status date minus arrival date\ncanceled: never after arrival; stay: never before it",
           xlabel="share of rows (%)", xlim=(0, 100), ylim=(-.8, 1.62))
    ax.legend(fontsize=7.5, loc="lower center", ncol=3, frameon=False)
    _bare(ax)

    # (c) parking spaces are never positive for a canceled booking
    ax = axes[0, 2]
    pos = d.RequiredCarParkingSpaces.gt(0)
    share = pos.groupby(y).mean().reindex([0, 1]).fillna(0)
    labels = [f"not canceled\n{int((pos & y.eq(0)).sum()):,} of {int(y.eq(0).sum()):,} rows",
              f"canceled\n{int((pos & y.eq(1)).sum()):,} of {int(y.eq(1).sum()):,} rows"]
    bars = ax.bar(labels, share.to_numpy(), color=["#276e87", "#bf552f"], width=.55)
    _value_labels(ax, bars, share.to_numpy(), fmt="{:.4f}", horizontal=False)
    ax.set(title="Parking spaces requested: only arrivals record a value", ylabel="share of rows > 0",
           ylim=(0, max(share.max() * 1.35, .01)))
    _bare(ax)

    # (d) the assigned room differs from the reserved room mostly for arrivals
    ax = axes[1, 0]
    mm = d.RoomMismatch.groupby(y).mean().reindex([0, 1]).fillna(0)
    bars = ax.bar(["not canceled", "canceled"], mm.to_numpy(), color=["#276e87", "#bf552f"], width=.55)
    _value_labels(ax, bars, mm.to_numpy(), fmt="{:.3f}", horizontal=False)
    ax.set(title="Room assigned differs from room reserved", ylabel="share of rows", ylim=(0, max(mm.max() * 1.35, .01)))
    ax.text(.5, .93, "asymmetry, not proof of timing", transform=ax.transAxes, ha="center", fontsize=8, color="#333")
    _bare(ax)

    # (e) previous cancellations for a guest flagged as not repeated
    ax = axes[1, 1]
    impossible = (d.PreviousCancellations.gt(0)) & d.IsRepeatedGuest.eq(0)
    labels = [f"prior cancels,\nnot repeated (n={int(impossible.sum()):,})",
              f"all other rows\n(n={int((~impossible).sum()):,})"]
    rates = [y[impossible].mean(), y[~impossible].mean()]
    bars = ax.barh(labels, rates, color=["#7a1f1f", "#276e87"], height=.5)
    _value_labels(ax, bars, rates, fmt="{:.3f}")
    ax.invert_yaxis()
    ax.set(title="PreviousCancellations: an impossible history, 99.9% canceled", xlabel="cancellation rate",
           xlim=(0, 1.15))
    _bare(ax)

    # (f) data defects: quality decisions, not leakage
    ax = axes[1, 2]
    iso = d.ArrivalDate.dt.isocalendar().week.astype(int)
    defects = [float(iso.ne(d.ArrivalDateWeekNumber.astype(int)).mean()), float(d.Company.isna().mean())]
    bars = ax.bar(["week number\ndisagrees with date", "Company\nmissing"], defects, color=["#8a6d3b", "#8a6d3b"],
                  width=.55)
    _value_labels(ax, bars, defects, fmt="{:.1%}", horizontal=False)
    ax.set(title="Data defects behind the 'quality' verdicts", ylabel="share of rows", ylim=(0, 1.12))
    _bare(ax)

    fig.suptitle("Structural evidence: what settles a column without a model\n"
                 "classification frame, train + validation only (test set locked)", fontsize=12)
    return save_fig(fig, cfg, "evidence_structural_checks")


# --------------------------------------------------------------------------------- 2. provenance map
def fig_provenance(ctx, cfg, ev):
    """Each column placed at the stage of the booking lifetime where its value exists, with its verdict and use."""
    summary = ev["summary"].copy()
    feats = ev["evidence"]
    used = {t: feats[t].set_index("column").used_in_config.astype(bool) for t in TASKS}
    stage_of = dict(zip(summary.column, [s for s in _stages(summary.column)]))
    summary["stage"] = summary.column.map(stage_of)
    summary["worst"] = summary[list(TASKS)].apply(lambda r: min((SEVERITY.get(v, 9) for v in r)), axis=1)
    order = {"creation": 0, "lifetime": 1, "outcome": 2, "diagnostic": 3}
    summary = summary.sort_values(["stage", "worst"], key=lambda s: s.map(order) if s.name == "stage" else s,
                                  ascending=[True, False]).reset_index(drop=True)
    xs = {"creation": 0., "lifetime": 1., "outcome": 2., "diagnostic": 3.}
    tx = {t: 4.6 + i * .85 for i, t in enumerate(TASKS)}
    fig, (ax, lax) = plt.subplots(2, 1, figsize=(13.2, 11.8), gridspec_kw={"height_ratios": [1, .028]},
                                  layout="constrained")
    lax.axis("off")
    for i, row in summary.iterrows():
        ypos = len(summary) - i
        verdict = min(TASKS, key=lambda t: -SEVERITY.get(row[t], 9))
        color = PALETTE.get(row[verdict], "#888")
        x = xs[row.stage]
        ax.plot([x, tx["classification"] - .35], [ypos, ypos], color="#d5d5d5", lw=.8, zorder=0)
        ax.plot([x], [ypos], "o", ms=7.5, color=color, zorder=2)
        ax.text(-.12, ypos, row.column, ha="right", va="center", fontsize=8)
        for t in TASKS:
            filled = bool(used[t].get(row.column, False))
            ax.plot([tx[t]], [ypos], "o", ms=6.5, mfc=color if filled else "white", mec=color, mew=1.4, zorder=2)
    ax.set_xlim(-2.5, tx["clustering"] + .45)
    ax.set_ylim(.3, len(summary) + .9)
    ax.set_xticks([xs[k] for k in ("creation", "lifetime", "outcome", "diagnostic")],
                  [STAGES[k] for k in ("creation", "lifetime", "outcome", "diagnostic")], fontsize=9)
    ax.set_xticks(list(tx.values()), [t for t in TASKS], fontsize=9, minor=True)
    ax.tick_params(axis="x", which="minor", length=0, pad=10)
    for k, t in enumerate(TASKS):
        ax.axvline(tx[t] - .42, color="#eeeeee", lw=1, zorder=0)
    ax.set_yticks([])
    ax.tick_params(axis="x", which="major", length=0, pad=6)
    for side in ("left", "right", "top"):
        ax.spines[side].set_visible(False)
    ax.grid(False)
    ax.set_xlabel("")
    handles = [Patch(facecolor=PALETTE[v], label=v.replace("_", " ")) for v in
               ("target", "outcome_derived", "post_booking_suspected", "quality", "unverified", "legitimate")]
    handles += [Line2D([], [], marker="o", ls="", mfc="#555", mec="#555", ms=6.5, label="used in the config"),
                Line2D([], [], marker="o", ls="", mfc="white", mec="#555", ms=6.5, label="excluded")]
    lax.legend(handles=handles, loc="center", ncol=8, fontsize=8.5, frameon=False)
    ax.set_title("Provenance map: where each column exists in the booking lifetime, and where the config uses it\n"
                 "dot colour = strongest verdict across the three tasks; filled dot = the column is an input",
                 fontsize=11.5, loc="left", pad=10)
    return save_fig(fig, cfg, "evidence_provenance_map")


def _stages(columns):
    from src.leakage.independent import lifecycle_of
    return [lifecycle_of(c) for c in columns]


# --------------------------------------------------------------------------------- 3. association evidence
def fig_association(cfg, task):
    """What the column scores alone, and what it adds to a neutral booking-time reference."""
    f = _read(cfg, f"evidence_features_{task}")
    if f is None:
        return None
    metric = "single_feature_AUC" if task == "classification" else "single_feature_R2"
    delta = f"delta_{METRIC[task]}_when_added"
    base = float(f.reference_metric.dropna().iloc[0]) if f.reference_metric.notna().any() else np.nan
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.9), layout="constrained")

    top = f[f[metric].notna()].nlargest(16, metric).iloc[::-1]
    ax = axes[0]
    bars = ax.barh(np.arange(len(top)), top[metric], color=[PALETTE.get(v, "#888") for v in top.verdict])
    ax.set_yticks(np.arange(len(top)), top.column, fontsize=8)
    ref = .5 if task == "classification" else 0.
    ax.axvline(ref, ls="--", lw=1, color="#555")
    _value_column(ax, top[metric].to_numpy())
    ax.set(title=f"Column on its own | {metric} chronological hold-out\n"
                 f"the neutral reference set scores {base:.4f}",
           xlabel=metric, xlim=(min(0., top[metric].min()) - (top[metric].max() - min(0., top[metric].min())) * .03,
                                max(1.0, top[metric].max()) if task == "classification" else top[metric].max()))
    _bare(ax)

    g = f[f[delta].notna()].copy()
    g = g.reindex(g[delta].abs().sort_values(ascending=False).index).head(16).iloc[::-1]
    ax = axes[1]
    bars = ax.barh(np.arange(len(g)), g[delta], color=[PALETTE.get(v, "#888") for v in g.verdict])
    ax.set_yticks(np.arange(len(g)), g.column, fontsize=8)
    ax.axvline(0, lw=1, color="#555")
    band = .003
    ax.axvspan(-band, band, color="#f0f0f0", zorder=0)
    _value_column(ax, g[delta].to_numpy(), fmt="{:+.4f}")
    ax.set(title=f"Gain when the column joins the reference set | delta {METRIC[task]}",
           xlabel=f"{delta}   (grey band = +/-0.003: a gain this small does not settle when a column is recorded)")
    _bare(ax)

    fig.legend(handles=[Patch(facecolor=PALETTE[v], label=v.replace("_", " ")) for v in
                        ("outcome_derived", "post_booking_suspected", "quality", "unverified", "legitimate")],
               loc="outside lower center", ncol=5, fontsize=8.5, frameon=False)
    fig.suptitle(f"Association evidence | {task} | train + validation only", fontsize=12)
    return save_fig(fig, cfg, f"evidence_association_{task}")


# --------------------------------------------------------------------------------- 4. cost of the decisions
def fig_leak_cost(ctx, cfg, task, quick=True):
    """What the condemned columns would be worth, and what the strict feature list costs."""
    cost = _read(cfg, f"audit_leak_cost_{task}")
    variants = _read(cfg, f"audit_variants_{task}")
    if cost is None and variants is None:
        print(f"  [figures] {task}: audit tables missing, computing them first (about 2 minutes with --quick)",
              flush=True)
        try:
            from src.leakage.audit import run_audit
            run_audit(ctx, cfg, quick=quick)
        except Exception as exc:                      # a failed audit must not stop the other figures
            print(f"  [figures] {task}: audit failed ({exc}); leak-cost figure skipped", flush=True)
            return []
        cost = _read(cfg, f"audit_leak_cost_{task}")
        variants = _read(cfg, f"audit_variants_{task}")
        if cost is None and variants is None:
            print(f"  [figures] {task}: audit wrote no tables; leak-cost figure skipped", flush=True)
            return []
    metric = METRIC[task]
    made = []
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 6.8), layout="constrained")
    if cost is not None:
        ax = axes[0]
        gain_col = f"gain_vs_reference_{metric}"
        c = cost.dropna(subset=[gain_col]).sort_values(gain_col).iloc[::-1]
        colors = []
        for setting in c.setting:
            verdict = setting.rsplit("(", 1)[-1].rstrip(")") if "(" in setting else "legitimate"
            colors.append(PALETTE.get(verdict, "#276e87"))
        bars = ax.barh(np.arange(len(c)), c[gain_col], color=colors)
        ax.set_yticks(np.arange(len(c)), [s.split(" (")[0] for s in c.setting], fontsize=8.5)
        ax.axvline(0, lw=1, color="#555")
        ax.invert_yaxis()
        _value_column(ax, c[gain_col].to_numpy(), fmt="{:+.4f}")
        base = c[c.setting.str.startswith("reference")][metric]
        ax.set(title=f"What one condemned column is worth on top of the reference | {metric}"
                     + (f"\nreference {metric} = {float(base.iloc[0]):.4f}" if len(base) else ""),
               xlabel=f"gain vs reference ({metric})")
        _bare(ax)
    else:
        axes[0].axis("off")
        axes[0].text(.5, .5, "audit_leak_cost table missing\nrun: python main.py audit --quick", ha="center",
                     va="center", transform=axes[0].transAxes, fontsize=10)
    if variants is not None:
        ax = axes[1]
        v = variants.set_index("variant").reindex([x for x in ("default", "strict", "unverified", "extended")
                                                   if x in variants.variant.values])
        colors = ["#276e87", "#4f8fa8", "#d98b3a", "#8a6d3b"][:len(v)]
        bars = ax.bar(v.index, v[metric], color=colors, width=.55)
        _value_labels(ax, bars, v[metric].to_numpy(), fmt="{:.4f}", horizontal=False, pad=.002)
        lo = v[metric].min()
        ax.set_ylim(max(0, lo - .03), min(1, v[metric].max() + .03))
        if {"default", "strict"} <= set(v.index):
            gap = v.loc["strict", metric] - v.loc["default", metric]
            ax.set_title(f"Feature-list variants | {metric}\nstrict - default = {gap:+.4f}", fontsize=10.5)
        else:
            ax.set_title(f"Feature-list variants | {metric}", fontsize=10.5)
        ax.set_ylabel(metric)
        _bare(ax)
    fig.suptitle(f"Cost of each decision | {task} | train + validation only\n"
                 "strict drops the columns whose timing is unverified; unverified and extended are stress tests, "
                 "not candidates", fontsize=11.5)
    made.append(save_fig(fig, cfg, f"evidence_leak_cost_{task}"))
    return made


# --------------------------------------------------------------------------------- 5. RF rank / drop / refit
def fig_rf(ctx, cfg, task, quick, rounds=4, threshold=.20):
    """Random Forest importance, one diagnostic column dropped per round, model refitted each time."""
    from src.leakage.investigation import forest_audit

    forest_audit(ctx, cfg, task, quick, rounds, threshold)
    scores = _read(cfg, f"investigation_rf_scores_{task}")
    ranks = _read(cfg, f"investigation_rf_ranks_{task}")
    if scores is None or ranks is None:
        return None
    metric = "roc_auc" if task == "classification" else "r2"
    verdicts = _verdicts(cfg, task)
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.2), layout="constrained")

    # left: the score after each drop and refit
    ax = axes[0]
    s = scores.copy()
    labels, colors = [], []
    for i, row in s.iterrows():
        if row.run == "project_default":
            labels.append("config\ndefault"); colors.append("#276e87")
        elif row.run == "conservative_reference":
            labels.append("conservative\nreference"); colors.append("#4f8fa8")
        else:
            n = row.run.split("_")[-1]
            prev = s.iloc[i - 1].drop_before_next
            dropped = prev if isinstance(prev, str) and prev else ""
            labels.append(f"round {n}" + (f"\nafter dropping\n{dropped}" if dropped else ""))
            # round 0 is the run that adds every condemned column; later rounds are coloured by what they dropped
            colors.append("#bf552f" if n == "0" or verdicts.get(dropped) in CONDEMNED_VERDICTS else "#9a9a9a")
    bars = ax.bar(range(len(s)), s[metric], color=colors, width=.6)
    _value_labels(ax, bars, s[metric].to_numpy(), fmt="{:.4f}", horizontal=False, pad=.001)
    ax.set_xticks(range(len(s)), labels, fontsize=8)
    lo, hi = s[metric].min(), s[metric].max()
    ax.set_ylim(max(0, lo - (hi - lo) * .45 - .01), hi + (hi - lo) * .12 + .01)
    ax.set(title=f"Validation {metric} after each drop and refit | {task}\n"
                 "round 0 adds every condemned column; a later round that drops a legitimate input (grey) is expected "
                 "to cost score, so read round 0 first",
           ylabel=metric)
    _bare(ax)

    # right: what the honest model leans on
    ax = axes[1]
    first = ranks[ranks.run.eq("project_default")].sort_values("rank").head(7).iloc[::-1]
    bars = ax.barh(np.arange(len(first)), first.impurity_share, color="#276e87")
    ax.set_yticks(np.arange(len(first)), first.feature, fontsize=8.5)
    for i, (_, row) in enumerate(first.iterrows()):
        drop = row.validation_permutation_drop
        ax.text(row.impurity_share + .008, i,
                "shuffle loss " + ("n/a" if pd.isna(drop) else f"{drop:+.4f}"),
                va="center", fontsize=7.5)
    ax.set(title="What the config's own model leans on\n"
                 "shuffle loss = validation score lost when that column is shuffled",
           xlabel="impurity share", xlim=(0, min(1.0, first.impurity_share.max() * 1.55)))
    _bare(ax)

    fig.suptitle(f"Random Forest rank, drop, refit | {task} | audit only, no config change", fontsize=12)
    return save_fig(fig, cfg, f"evidence_rf_rank_drop_refit_{task}")


# --------------------------------------------------------------------------------- 6. clustering, no target
def fig_cluster(ctx, cfg, quick):
    """Do the segments depend on a column? No supervised target is passed to any of these runs."""
    from src.leakage.investigation import cluster_audit

    cluster_audit(ctx, cfg, quick)
    t = _read(cfg, "investigation_cluster_sensitivity")
    if t is None:
        return None
    verdicts = _verdicts(cfg, "clustering")
    fig, axes = plt.subplots(1, 2, figsize=(15.4, 7.4), layout="constrained")

    ax = axes[0]
    order = t.sort_values("adjusted_rand_vs_reference", ascending=False)
    colors = ["#9a9a9a" if r in ("conservative_reference", "project_default") else PALETTE.get(verdicts.get(r), "#888")
              for r in order.run]
    ax.barh(np.arange(len(order)), order.adjusted_rand_vs_reference, color=colors)
    ax.set_yticks(np.arange(len(order)), order.run, fontsize=7.5)
    ax.invert_yaxis()
    ax.axvline(1, ls="--", lw=1, color="#555")
    _value_column(ax, order.adjusted_rand_vs_reference.to_numpy())
    ax.set(title="Segments after one column joins the reference\n"
                 "adjusted Rand index (1 = identical segments); grey = the reference itself",
           xlabel="adjusted Rand index", xlim=(0, 1.02))
    _bare(ax)

    ax = axes[1]
    order2 = t.sort_values("silhouette", ascending=False)
    colors2 = ["#9a9a9a" if r in ("conservative_reference", "project_default") else PALETTE.get(verdicts.get(r), "#888")
               for r in order2.run]
    ax.barh(np.arange(len(order2)), order2.silhouette, color=colors2)
    ax.set_yticks(np.arange(len(order2)), order2.run, fontsize=7.5)
    ax.invert_yaxis()
    ref = float(t.loc[t.run.eq("conservative_reference"), "silhouette"].iloc[0])
    ax.axvline(ref, ls="--", lw=1, color="#555")
    _value_column(ax, order2.silhouette.to_numpy())
    ax.set(title=f"Silhouette of the same runs (reference {ref:.3f})\n"
                 "no run separates better than the reference",
           xlabel="silhouette", xlim=(0, max(.35, order2.silhouette.max() * 1.05)))
    _bare(ax)

    fig.legend(handles=[Patch(facecolor=PALETTE[v], label=v.replace("_", " ")) for v in
                        ("outcome_derived", "post_booking_suspected", "unverified", "legitimate")],
               loc="outside lower center", ncol=4, fontsize=8.5, frameon=False)
    fig.suptitle(f"Clustering sensitivity | fixed k = {int(t.k.iloc[0])}, {int(t.rows.iloc[0]):,} pre-test bookings, "
                 "no target passed", fontsize=12)
    return save_fig(fig, cfg, "evidence_cluster_no_target")


# --------------------------------------------------------------------------------- 7. readable verdict matrix
def fig_matrix(cfg, ev):
    """One cell per column and task: the verdict, and whether the config uses the column."""
    summary = ev["summary"].copy()
    feats = ev["evidence"]
    used = {t: feats[t].set_index("column").used_in_config.astype(bool) for t in TASKS}
    summary["worst"] = summary[list(TASKS)].apply(lambda r: max(SEVERITY.get(v, 9) for v in r), axis=1)
    summary = summary.sort_values("worst", ascending=False).reset_index(drop=True)
    fig, (ax, lax) = plt.subplots(2, 1, figsize=(9.6, 12), gridspec_kw={"height_ratios": [1, .026]},
                                  layout="constrained")
    lax.axis("off")
    for i, row in summary.iterrows():
        for j, t in enumerate(TASKS):
            verdict = row[t]
            color = PALETTE.get(verdict, "#dddddd")
            ax.add_patch(plt.Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", lw=1.2))
            dark = verdict in ("target", "outcome_derived", "post_booking_suspected", "quality", "legitimate")
            ax.text(j + .5, i + .58, verdict.replace("_", " "), ha="center", va="center", fontsize=7.6,
                    color="white" if dark else "#1a1a1a")
            if bool(used[t].get(row.column, False)):
                ax.text(j + .5, i + .28, "used", ha="center", va="center", fontsize=6.8,
                        color="white" if dark else "#1a1a1a", alpha=.9)
    ax.set_xlim(0, len(TASKS))
    ax.set_ylim(len(summary), 0)
    ax.set_xticks(np.arange(len(TASKS)) + .5, TASKS, fontsize=9.5)
    names = [c + (" (audit only)" if c in ("RoomMismatch", "StatusDaysFromArrival", "LifeDays") else "")
             for c in summary.column]
    ax.set_yticks(np.arange(len(summary)) + .5, names, fontsize=8)
    ax.tick_params(length=0)
    for side in ("left", "right", "top", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(False)
    handles = [Patch(facecolor=PALETTE[v], label=v.replace("_", " ")) for v in
               ("target", "outcome_derived", "post_booking_suspected", "quality", "unverified", "legitimate")]
    lax.legend(handles=handles, loc="center", ncol=6, fontsize=8.5, frameon=False)
    ax.set_title("Verdict per column and task, with the config's use of each column\n"
                 "read down a column to see every decision for one task", fontsize=11.5, loc="left", pad=10)
    return save_fig(fig, cfg, "evidence_decision_matrix")


# --------------------------------------------------------------------------------- index
INDEX = """# Figures that derive the leakage decisions

Generated by `python main.py evidence-figures` (add `--quick` for smaller samples). Every figure is drawn from
this project's own data and tables. Only the training and validation splits are read; the test split stays locked
(`split.test_locked: true`).

## Reading order for a review

1. `evidence_structural_checks.png` - the facts that settle a column with no model.
2. `evidence_provenance_map.png` - where each column exists in the booking lifetime, and where the config uses it.
3. `evidence_association_classification.png` / `evidence_association_regression.png` - what each column scores
   alone, and what it adds to a neutral booking-time reference.
4. `evidence_leak_cost_classification.png` / `evidence_leak_cost_regression.png` - what adding a condemned column
   would be worth, and what the strict feature list costs.
5. `evidence_rf_rank_drop_refit_classification.png` / `..._regression.png` - Random Forest importance with one
   column dropped and the model refitted per round.
6. `evidence_cluster_no_target.png` - the same question for clustering, with no target passed.
7. `evidence_decision_matrix.png` - one screen with every verdict and the config's use of the column.

## What each figure supports

| Figure | Decisions it supports | What it does not prove |
| --- | --- | --- |
| structural checks | ReservationStatus, ReservationStatusDate and the status-date gap carry the outcome; RequiredCarParkingSpaces and the assigned room are recorded only for arrivals; the raw PreviousCancellations counter is logically impossible for some non-repeat guests; ArrivalDateWeekNumber and Company are data defects | nothing about columns whose value exists at booking time and is only updated later |
| provenance map | which columns are booking-time values, which are stored once and could have been rewritten, which exist only after the outcome | it is documented reasoning about a hotel PMS, not a statistical result, so it can produce "unverified" but never "proven leak" |
| association figures | how much each column carries on its own and what it adds to the reference | a small gain does not settle when a column is recorded; a large gain is not by itself proof of leakage |
| leak cost | the size of the leak each condemned column would create, and that the strict list costs almost nothing | it does not make the strict list mandatory, it prices it |
| RF rank/drop/refit | which columns the model leans on, and that dropping them and refitting barely moves validation | importance is not causal, and a low rank does not prove timing |
| clustering, no target | that the segments are built without the outcome, and how far they move when a column joins | a segment label is descriptive, not predictive |
| decision matrix | the whole decision set on one screen | it repeats the verdicts; it does not add evidence |

## Terms

- **proven from data** - a structural fact in the file settles it.
- **post-booking (suspected)** - the value exists in one class only. That is strong asymmetry, not proof of when
  the field was written.
- **unverified** - the timing or the snapshot cannot be settled from this file. Excluding such a column is a
  stated assumption, not a proven leak.
- **quality** - a data defect, not a leakage question.

## Existing figures from the other commands

`python main.py evidence` also writes `evidence_scan_*`, `evidence_ablation_*`, `evidence_cluster_sensitivity`
and `evidence_verdict_matrix`. They show the same evidence in a rougher style: no colour key, gridlines across the
bars, and the verdict matrix prints black text on the dark "legitimate" cells. Use the figures above when
presenting; the older ones stay as the command's own output.

## Two things to say out loud when presenting

- A column that shows no gain, or that leaves the segments unchanged, is not thereby proven safe. In the clustering
  figure, `ReservationStatusDate` leaves the segments identical (adjusted Rand index 1.000) because a date encoded
  as categories adds no usable distance signal. That is a preprocessing artifact, not evidence about leakage.
- `ArrivalDateWeekNumber` is a data defect: it disagrees with the ISO week of the arrival date on about 68% of
  train+validation rows, not half.

## Tables behind the figures

`outputs/tables/leakage/*/evidence_features_*.csv`, `evidence_verdict_summary.csv`, `audit_variants_*.csv`,
`audit_leak_cost_*.csv`, `investigation_rf_scores_*.csv`, `investigation_rf_ranks_*.csv`,
`investigation_cluster_sensitivity.csv`.
"""


def write_index(cfg, made):
    path = ROOT / "reports" / "evidence_figures_index.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    body = INDEX
    if made:
        fig_root = ROOT / cfg["paths"]["outputs"] / "figures"
        lines = [f"- `{(fig_root / group_for(p.stem, 'figure') / p.name).relative_to(ROOT).as_posix()}`"
                 for p in made]
        body += "\n## Files written by this run\n\n" + "\n".join(lines) + "\n"
    path.write_text(body, encoding="utf-8")
    return path


# --------------------------------------------------------------------------------- driver
def run_evidence_figures(ctx, cfg, quick=False, only="all"):
    from src.leakage.independent import run_independent

    wanted = {g.strip() for g in (only or "all").split(",") if g.strip()}
    if "all" in wanted:
        wanted = set(GROUPS)
    unknown = wanted - set(GROUPS)
    if unknown:
        raise ValueError(f"unknown group(s) {sorted(unknown)}; choose from {', '.join(GROUPS)} or all")

    print(f"  [figures] groups: {', '.join(sorted(wanted))} (quick={quick})", flush=True)
    need_evidence = bool(wanted & {"structural", "provenance", "matrix"})
    ev = run_independent(ctx, cfg, quick=quick) if need_evidence else {"evidence": {}, "summary": pd.DataFrame()}
    made = []

    if "structural" in wanted:
        made.append(fig_structural(ctx, cfg))
        print("  [figures] structural evidence written", flush=True)
    if "provenance" in wanted:
        made.append(fig_provenance(ctx, cfg, ev))
        print("  [figures] provenance map written", flush=True)
    if "association" in wanted:
        for task in ("classification", "regression"):
            p = fig_association(cfg, task)
            if p:
                made.append(p)
        print("  [figures] association figures written", flush=True)
    if "leakcost" in wanted:
        written = []
        for task in ("classification", "regression"):
            written.extend(fig_leak_cost(ctx, cfg, task, quick=quick))
        made.extend(written)
        if written:
            print("  [figures] leak-cost figures written", flush=True)
    if "rf" in wanted:
        for task in ("classification", "regression"):
            p = fig_rf(ctx, cfg, task, quick)
            if p:
                made.append(p)
        print("  [figures] RF rank/drop/refit figures written", flush=True)
    if "cluster" in wanted:
        p = fig_cluster(ctx, cfg, quick)
        if p:
            made.append(p)
        print("  [figures] clustering sensitivity written", flush=True)
    if "matrix" in wanted:
        made.append(fig_matrix(cfg, ev))
        print("  [figures] decision matrix written", flush=True)

    made = [p for p in made if p is not None]
    index = write_index(cfg, made)
    print(f"  [figures] {len(made)} figures in outputs/figures, explanation in {index.relative_to(ROOT)}", flush=True)
    return made
