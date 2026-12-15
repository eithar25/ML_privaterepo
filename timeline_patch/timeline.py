"""Timeline evidence for the leakage register.      python main.py timeline --task all [--features A,B]

QUESTION  Does a feature carry information that does NOT exist yet when the booking is created?

IDEA      Every booking has a LIFE. It is created on  BookDate = ArrivalDate - LeadTime  and it ends either when it is
          cancelled (ReservationStatusDate) or at arrival (it stays). The database stores the value a field had AT THE END of
          that life. A field fixed at creation cannot depend on how the booking ended or how long it lived.

FOUR TESTS (each can PROVE that a field is filled in after creation; none can prove the opposite, see LIMITS)
  1 TIMESTAMP       the field is the status or its date: ReservationStatusDate is later than BookDate in almost every row.
  2 STRUCTURAL ZERO the value never occurs in one outcome group (for example parking spaces: 0 for EVERY cancelled booking) while it
                    occurs in >= 1% of the other group: it is only recorded for bookings that reach arrival.
  3 DOSE-RESPONSE   cancelled bookings only: mean of the feature against the FRACTION of the booking's life that had passed when it was
                    cancelled, compared early (<= 25%) against late (>= 75%), with guest TYPE held fixed (segment x deposit x customer
                    type x lead-time band). d_adjusted = (late - early) / SD. A value written during the booking's life grows with age.
  4 NO-SHOW         a No-Show never cancelled and never checked in. A field written at check-in or after commitment looks like the
                    cancelled bookings for No-Shows; a field fixed at creation looks like the stayers. noshow_position = 0 means
                    "like cancelled", 1 means "like checked out".
VERDICT   DIRECT (the feature alone nearly determines the target, or it is the status) |
          FILLED AFTER BOOKING (test 1, 2, 3 with |d_adjusted| >= D_PROVEN, or 4 fired) | NOT DEMONSTRATED (no test fired).
LIMITS    The data holds ONE snapshot per booking, so the tests can prove post-booking filling but cannot prove "known at creation".
          Guest-type attributes (segment, country, customer type) keep a residual selection effect of up to ~0.19 SD in test 3: that
          is the noise floor, D_PROVEN is set above it. "NOT DEMONSTRATED" for an EXCLUDED feature means the exclusion rests on the
          dataset's own definition of the field, which must be cited; for an INCLUDED feature it means no timeline evidence of
          post-booking information was found (all four tests are run on them as a negative control).
Only bookings that arrive BEFORE the locked test period are used. The test set is never read.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import spearmanr
from sklearn.metrics import roc_auc_score

from src.common import ROOT, save_table
from src.features.builders import feature_lists

MIN_LEAD = 30                     # shorter bookings have almost no life to measure a fraction on
EARLY, LATE = 0.25, 0.75
D_PROVEN = 0.25                   # test 3: above the largest residual selection effect of the control attributes (~0.19)
NOSHOW_POSITION, NOSHOW_GAP, NOSHOW_MIN_N = 0.30, 0.25, 100     # test 4: close to "cancelled", real gap (SD), enough No-Shows
ZERO_OTHER_SHARE, ZERO_MIN_N = 0.01, 200                       # test 2
DIRECT_STRENGTH = 0.95
STRAT = ["MarketSegment", "DepositType", "CustomerType", "lead_band"]
BLUE, RED, GREEN, ORANGE = "#4f81bd", "#c0504d", "#58a05a", "#e8912d"
VERDICT_COLOR = {"DIRECT": RED, "FILLED AFTER BOOKING": RED, "NOT DEMONSTRATED": GREEN}

# columns whose numeric meaning is not the raw column
SPECIAL = {
    "ReservationStatusDate": ("days from arrival to the status date", lambda d: d.StatusDaysFromArrival),
    "ReservationStatus": ("status is Check-Out", lambda d: (d.ReservationStatus == "Check-Out").astype(float)),
    "AssignedRoomType": ("assigned room differs from reserved room", lambda d: (d.AssignedRoomType != d.ReservedRoomType).astype(float)),
    "Company": ("booking has a company", lambda d: d.Company.notna().astype(float)),
}
SKIP = {"IsCanceled", "ADR"}


# ----------------------------------------------------------------------------------------------------------- data
def lifecycle_frame(ctx, cfg, task):
    """Cleaned bookings that arrive before the test period, with the life of each booking reconstructed."""
    d = ctx.d[ctx.d.ArrivalDate < pd.Timestamp(cfg["split"]["test_start"])].copy()
    if task == "regression" and cfg["tasks"]["regression"].get("drop_non_complementary_zero_adr"):
        d = d[~((d.ADR == 0) & (d.MarketSegment != "Complementary"))]
    d["BookDate"] = d.ArrivalDate - pd.to_timedelta(d.LeadTime, unit="D")
    end = d.StatusDate.where(d.IsCanceled == 1, d.ArrivalDate)               # cancelled: ends at the cancellation, else at arrival
    d["age_days"] = (end - d.BookDate).dt.days.clip(lower=0)
    d["frac"] = (d.age_days / d.LeadTime.where(d.LeadTime >= MIN_LEAD)).clip(upper=1)
    d["status_delay"] = (d.StatusDate - d.BookDate).dt.days
    d["StatusDaysFromArrival"] = (d.StatusDate - d.ArrivalDate).dt.days
    d["lead_band"] = pd.cut(d.LeadTime, [-1, 29, 60, 120, 240, 5000], labels=False)
    return d.reset_index(drop=True)


def candidates(cfg, task):
    """Every feature the task uses, plus every column the leakage register excludes or replaces for this task."""
    num, cat = feature_lists(cfg, task)
    rows = [(f, "included", "") for f in num + cat]
    for r in cfg["leakage_register"]:
        col = r["column"]
        if r.get(task) in ("exclude", "replaced") and col not in SKIP and col not in num + cat:
            rows.append((col, "EXCLUDED", r.get("risk") or r.get("lifecycle", "")))   # registers record either a risk class or a lifecycle stage
    return rows


def view(d, name):
    """(label, numeric Series): the number that stands for this feature. Categorical -> indicator of its most common value."""
    if name in SPECIAL:
        label, fn = SPECIAL[name]
        return label, fn(d).astype(float)
    s = d[name]
    if pd.api.types.is_numeric_dtype(s):
        return name, s.astype(float)
    mode = s.mode().iloc[0]
    return f"{name} is '{mode}'", (s == mode).astype(float)


# -------------------------------------------------------------------------------------------------------- numbers
def _strength(x, y, task):
    if x.nunique() < 2:
        return 0.5 if task == "classification" else 0.0
    if task == "classification":
        a = roc_auc_score(y, x)
        return abs(a - 0.5) + 0.5
    r = spearmanr(x, y)[0]
    return 0.0 if np.isnan(r) else abs(r)


def _adjusted_dose_response(d, x, name):
    """(late - early) / SD among cancelled bookings, inside strata of guest type and lead-time band (the feature itself is not a stratifier)."""
    sd = x[d.frac.notna()].std()
    ok = d.frac.notna() & (d.IsCanceled == 1)
    keys, num, den = [k for k in STRAT if k != name], 0.0, 0
    for _, g in d[ok].groupby(keys, observed=True):
        e, l = g[g.frac <= EARLY].index, g[g.frac >= LATE].index
        if len(e) >= 20 and len(l) >= 20:
            w = min(len(e), len(l))
            num, den = num + w * (x[l].mean() - x[e].mean()), den + w
    return (num / den / sd) if den and sd else np.nan


def measure(d, x, task, name=""):
    y = d.IsCanceled if task == "classification" else d.ADR
    ok = d.frac.notna()
    ca, st = ok & (d.IsCanceled == 1), ok & (d.IsCanceled == 0)
    sd = x.std()
    m = {"rho_frac": np.nan, "p_frac": np.nan, "d_raw": 0.0, "d_adjusted": 0.0}
    if ca.sum() > 100 and sd and not np.isnan(sd) and x[ca].nunique() > 1:                      # test 3
        rho, p = spearmanr(x[ca], d.frac[ca])
        early, late = x[ca & (d.frac <= EARLY)].mean(), x[ca & (d.frac >= LATE)].mean()
        m.update(rho_frac=rho, p_frac=p, d_raw=(late - early) / sd, d_adjusted=_adjusted_dose_response(d, x, name))
    c, s_ = x[d.IsCanceled == 1], x[d.IsCanceled == 0]                                            # test 2
    m.update(nonzero_cancelled=(c != 0).mean(), nonzero_stayed=(s_ != 0).mean(), n_cancelled=len(c), n_stayed=len(s_))
    by = {k: x[d.ReservationStatus == k] for k in ("Canceled", "No-Show", "Check-Out")}          # test 4
    mc, mn, mo = by["Canceled"].mean(), by["No-Show"].mean(), by["Check-Out"].mean()
    m.update(mean_canceled=mc, mean_noshow=mn, mean_checkout=mo, n_noshow=len(by["No-Show"]),
             noshow_gap_sd=(mo - mc) / sd if sd else np.nan, noshow_position=(mn - mc) / (mo - mc) if abs(mo - mc) > 1e-9 else np.nan)
    m["strength"] = _strength(x, y, task)
    return m


def verdict(m, task, name):
    """(verdict, which tests fired)"""
    fired = []
    if name in ("ReservationStatus", "ReservationStatusDate") and m.get("set_after_booking_share", 0) >= 0.9:
        fired.append(f"1 timestamp: set after booking in {m['set_after_booking_share']:.0%} of rows")
    z_c = m["nonzero_cancelled"] == 0 and m["nonzero_stayed"] >= ZERO_OTHER_SHARE and m["n_cancelled"] >= ZERO_MIN_N
    z_s = m["nonzero_stayed"] == 0 and m["nonzero_cancelled"] >= ZERO_OTHER_SHARE and m["n_stayed"] >= ZERO_MIN_N
    if z_c or z_s:
        fired.append(f"2 structural zero: non-zero in {m['nonzero_stayed']:.1%} of stayed vs {m['nonzero_cancelled']:.1%} of cancelled")
    if abs(m["d_adjusted"]) >= D_PROVEN and m["p_frac"] < 1e-3:
        fired.append(f"3 dose-response: d_adjusted {m['d_adjusted']:+.2f}")
    if (m["n_noshow"] >= NOSHOW_MIN_N and abs(m["noshow_gap_sd"]) >= NOSHOW_GAP and not np.isnan(m["noshow_position"])
            and m["noshow_position"] <= NOSHOW_POSITION):
        fired.append(f"4 no-show looks like cancelled (position {m['noshow_position']:.2f})")
    if task == "classification" and m["strength"] >= DIRECT_STRENGTH:
        return "DIRECT", "; ".join(fired + [f"alone it gives AUC {m['strength']:.3f}"])
    if fired:
        return "FILLED AFTER BOOKING", "; ".join(fired)
    return "NOT DEMONSTRATED", "no test fired"


def register_check(role, v):
    proven = v in ("DIRECT", "FILLED AFTER BOOKING")
    if role == "EXCLUDED":
        return "exclusion PROVEN by the data" if proven else "not provable from this data: cite the dataset's definition of the field"
    return "INCLUDED BUT FLAGGED: review" if proven else "no timeline evidence of post-booking information"


# ---------------------------------------------------------------------------------------------------------- figure
def _bins_for_target(x, y, n=8):
    if x.nunique() <= n:
        key = x
    else:
        key = pd.qcut(x.rank(method="first"), n, labels=False)
    g = pd.DataFrame({"k": key, "x": x, "y": y}).groupby("k", observed=True)
    return g.x.mean(), g.y.mean(), g.size()


def plot_feature(d, name, label, role, m, v, why, task, folder):
    _, x = view(d, name)
    fig, ax = plt.subplots(1, 4, figsize=(22, 4.4))
    ok = d.frac.notna()
    ca, st = d[ok & (d.IsCanceled == 1)], d[ok & (d.IsCanceled == 0)]
    # A: dose-response with the fraction of the booking's life elapsed (test 3)
    b = pd.cut(ca.frac, np.linspace(0, 1, 11), include_lowest=True)
    g = x[ca.index].groupby(b, observed=True).agg(["mean", "std", "size"])
    ax[0].errorbar([(i.left + i.right) / 2 for i in g.index], g["mean"], yerr=1.96 * g["std"] / np.sqrt(g["size"]), fmt="o-", color=RED, capsize=3, label="cancelled")
    ax[0].axhline(x[st.index].mean(), color=BLUE, ls="--", label="stayed")
    ax[0].set_xlabel("share of the booking's life gone when it was cancelled"); ax[0].set_ylabel(label[:38]); ax[0].legend(fontsize=8)
    ax[0].set_title(f"A  Dose-response (test 3): d_adjusted {m['d_adjusted']:+.2f}, raw {m['d_raw']:+.2f}", fontsize=10)
    # B: by final status (test 4)
    vals = [m["mean_canceled"], m["mean_noshow"], m["mean_checkout"]]
    ax[1].bar(["Canceled", f"No-Show\n(n={m['n_noshow']})", "Check-Out"], vals, color=[RED, ORANGE, BLUE])
    for i, val in enumerate(vals):
        ax[1].text(i, val, f"{val:.3g}", ha="center", va="bottom", fontsize=8)
    pos = f"{m['noshow_position']:.2f}" if not np.isnan(m["noshow_position"]) else "n/a"
    ax[1].set_title(f"B  By final status (test 4): no-show position {pos}\n(0 = like cancelled, 1 = like checked out)", fontsize=10)
    # C: same age, different outcome
    edges, names = [-1, 1, 7, 14, 30, 60, 120, 240, 2000], ["0-1", "2-7", "8-14", "15-30", "31-60", "61-120", "121-240", "240+"]
    bb = pd.cut(d.age_days, edges, labels=names)
    for flag, col, lab in ((1, RED, "cancelled"), (0, BLUE, "stayed")):
        mm = x[d.IsCanceled == flag].groupby(bb[d.IsCanceled == flag], observed=False).mean()
        ax[2].plot(range(len(names)), mm.reindex(names).values, "o-", color=col, label=lab)
    ax[2].set_xticks(range(len(names))); ax[2].set_xticklabels(names, fontsize=8); ax[2].legend(fontsize=8)
    ax[2].set_xlabel("booking age in days when it ended")
    ax[2].set_title(f"C  Same age: non-zero cancelled {m['nonzero_cancelled']:.1%} / stayed {m['nonzero_stayed']:.1%}", fontsize=10)
    # D: link to the target
    y = d.IsCanceled if task == "classification" else d.ADR
    xm, ym, n = _bins_for_target(x, y)
    ax[3].bar(range(len(ym)), ym, color=GREEN)
    ax[3].set_xticks(range(len(xm))); ax[3].set_xticklabels([f"{v_:.2g}" for v_ in xm], fontsize=8)
    for i, (yy, nn) in enumerate(zip(ym, n)):
        ax[3].text(i, yy, f"n={nn}", ha="center", va="bottom", fontsize=7)
    ax[3].set_xlabel("feature value (bin mean)"); ax[3].set_ylabel("cancellation rate" if task == "classification" else "mean ADR")
    ax[3].set_title(f"D  Link to the target ({'AUC' if task == 'classification' else '|rho|'} {m['strength']:.3f})", fontsize=10)
    fig.suptitle(f"{label}   [{role}]   {v}\n{why}", color=VERDICT_COLOR[v], fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(folder / f"timeline_{task}_{name}.png", dpi=105, bbox_inches="tight")
    plt.close(fig)


def overview(rows, task, folder):
    df = pd.DataFrame(rows).sort_values("d_adjusted", key=abs)
    fig, ax = plt.subplots(figsize=(10, 0.32 * len(df) + 1.6))
    ax.barh(df.feature, df.d_adjusted, color=[VERDICT_COLOR[v] for v in df.verdict])
    for x_ in (-D_PROVEN, D_PROVEN):
        ax.axvline(x_, color="k", ls=":", lw=.8)
    ax.set_xlabel(f"test 3: d_adjusted = (mean cancelled late - early) / SD, guest type held fixed. Beyond the dotted lines (+/-{D_PROVEN}) = proven")
    ax.set_title(f"{task}: red = proven to be filled after booking (by any of the 4 tests), green = no evidence found")
    fig.tight_layout(); fig.savefig(folder / f"timeline_{task}_overview.png", dpi=105, bbox_inches="tight"); plt.close(fig)


def run_timeline(ctx, cfg, task, only=None):
    folder = ROOT / cfg["paths"]["outputs"] / "figures" / "timeline"
    folder.mkdir(parents=True, exist_ok=True)
    d = lifecycle_frame(ctx, cfg, task)
    print(f"[timeline / {task}] {len(d):,} bookings arriving before the test period "
          f"({int(d.frac.notna().sum()):,} with lead time >= {MIN_LEAD} days; {int((d.ReservationStatus == 'No-Show').sum())} No-Shows)", flush=True)
    rows = []
    for name, role, risk in candidates(cfg, task):
        if only and name not in only or (name not in d.columns and name not in SPECIAL):
            continue
        label, x = view(d, name)
        m = measure(d, x, task, name)
        if name in ("ReservationStatus", "ReservationStatusDate"):
            m["set_after_booking_share"] = float((d.status_delay > 0).mean())
        v, why = verdict(m, task, name)
        rows.append({"feature": name, "meaning": label, "role": role, "register_risk": risk, **m, "verdict": v, "tests_fired": why,
                     "register_check": register_check(role, v)})
        plot_feature(d, name, label, role, m, v, why, task, folder)
        print(f"  {name:28s} {role:9s} {v:21s} {why[:90]}", flush=True)
    df = pd.DataFrame(rows)
    save_table(df.round(4), cfg, f"leakage_timeline_{task}", index=False)
    overview(rows, task, folder)
    return df
