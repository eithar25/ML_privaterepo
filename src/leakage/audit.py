"""Automated, re-runnable leakage audit for the three tasks.

The audit does not start from the config: `run_independent` re-derives a verdict for all 31 source columns and the
audit diagnostics, then this module (a) checks the pipeline's structural integrity and (b) reports every place where
the config's decisions and that evidence disagree. Only two disagreements are failures: using a column the evidence
condemns (label, proven leak, data defect), and using the task's own label. Using a column whose timing is merely
unverified is reported, because it is an assumption the report has to state.

Everything uses TRAIN (fit) and VALIDATION (score). The test set stays locked.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import TargetEncoder

from src.common import save_table
from src.features.builders import assert_no_forbidden, feature_lists, used_source_columns
from src.leakage.independent import (_fit_score, _split, add_diagnostics, candidates, feature_evidence,
                                     run_independent)
from src.preprocessing.pipelines import QuantileClipper, make_preprocessor

TASKS = ("classification", "regression", "clustering")
CONDEMNED = ("target", "outcome_derived", "post_booking_suspected", "quality")


def _hgb(task, seed, iters):
    if task == "classification":
        return HistGradientBoostingClassifier(max_iter=iters, early_stopping=False, random_state=seed)
    return HistGradientBoostingRegressor(max_iter=iters, early_stopping=False, random_state=seed)


def run_audit(ctx, cfg, quick=False, rf_rounds=4, rf_threshold=.20):
    seed = cfg["project"]["seed"]
    checks = []

    def add(task, name, ok, detail):
        checks.append({"task": task, "check": name, "result": "PASS" if ok else "FAIL", "detail": detail})

    # ---- 0. independent evidence over every column ---------------------------------------------------------
    ev = run_independent(ctx, cfg, quick=quick)
    summary = ev["summary"]
    save_table(pd.DataFrame(cfg["leakage_register"]), cfg, "leakage_register", index=False)

    # ---- 1. the register covers every source column, with a reason ----------------------------------------
    reg = pd.DataFrame(cfg["leakage_register"])
    add("all", "Every one of the 31 source columns has an explicit decision", set(ctx.source_cols) == set(reg.column),
        "missing: " + (", ".join(sorted(set(ctx.source_cols) - set(reg.column))) or "none"))
    add("all", "Every decision carries its evidence and a reason",
        bool(reg.evidence.notna().all() and reg.reason.notna().all() and reg.test.notna().all()),
        f"evidence values used: {', '.join(sorted(reg.evidence.unique()))}")
    accounted = used_source_columns(cfg) | set(reg.column)
    add("all", "Every source column is used or explicitly excluded", not (set(ctx.source_cols) - accounted),
        "unaccounted: " + (", ".join(sorted(set(ctx.source_cols) - accounted)) or "none"))

    # ---- 2. per-task feature sets and the guard -----------------------------------------------------------
    for task in TASKS:
        num, cat = feature_lists(cfg, task)
        banned = set(reg.loc[reg[task].isin(["exclude", "target", "replaced"]), "column"])
        add(task, "No excluded / replaced / label column is a feature", not (set(num + cat) & banned),
            f"{len(num + cat)} features; {len(banned)} columns are not admissible")
        target = cfg["tasks"][task]["target"]
        add(task, "Target is never an input feature", target is None or target not in num + cat,
            f"target = {target}")
        try:                                                     # the guard must refuse a condemned column
            assert_no_forbidden(cfg, task, [c for c in ctx.source_cols if c in banned][:1] or ["IsCanceled"])
            add(task, "Guard refuses an inadmissible column", False, "no error raised")
        except ValueError:
            add(task, "Guard refuses an inadmissible column", True, "ValueError raised as expected")

    # ---- 3. config vs evidence ---------------------------------------------------------------------------
    for task in ("classification", "regression", "clustering"):
        bad = ev["evidence"][task]
        used_bad = bad[(bad.used_in_config) & (bad.verdict.isin(CONDEMNED))]
        add(task, "Config uses nothing the evidence condemns", not len(used_bad),
            "condemned but used: " + (", ".join(used_bad.column) or "none"))
        unv = bad[(bad.used_in_config) & (bad.verdict == "unverified")]
        add(task, "Every unverified column in use is declared in the register", len(unv) == 0 or
            bool(reg.set_index("column").loc[unv.column, "evidence"].eq("unverified").all()),
            "in use with unverified timing: " + (", ".join(unv.column) or "none") +
            " (an assumption the report must state, not a failure)")

    # ---- 4. split integrity -------------------------------------------------------------------------------
    for task in ("classification", "regression"):
        sp = ctx.splits[task]
        add(task, "train < validation < test chronologically",
            sp.train.ArrivalDate.max() < sp.val.ArrivalDate.min() and sp.val.ArrivalDate.max() < sp._test.ArrivalDate.min(),
            f"{sp.train.ArrivalDate.max().date()} < {sp.val.ArrivalDate.min().date()}, "
            f"{sp.val.ArrivalDate.max().date()} < {sp._test.ArrivalDate.min().date()}")
        idx = [set(sp.train.index), set(sp.val.index), set(sp._test.index)]
        add(task, "No row shared between train / validation / test",
            not (idx[0] & idx[1] or idx[0] & idx[2] or idx[1] & idx[2]), "index sets disjoint")
        add(task, "No exact duplicate record anywhere",
            not pd.concat([sp.train, sp.val, sp._test]).duplicated(subset=ctx.source_cols).any(),
            "checked on the 31 source columns")
        try:
            _ = sp.test
            add(task, "Final test set is locked in Milestone 1", False, "accessing .test did not raise")
        except PermissionError:
            add(task, "Final test set is locked in Milestone 1", True, "accessing .test raises PermissionError")

    # ---- 5. preprocessing statistics come from TRAIN only -------------------------------------------------
    task = "classification"
    sp = ctx.splits[task]
    num, cat = feature_lists(cfg, task)
    pre = make_preprocessor(num, cat, cfg, True).fit(sp.train[num + cat])
    skew = [c for c in num if c in cfg["preprocessing"]["skewed_for_log1p"]]
    clip = pre.named_transformers_["skew"].named_steps["clip"]
    from_train = np.nanquantile(sp.train[skew].astype(float).values, cfg["preprocessing"]["winsor_upper"], axis=0)
    add(task, "Winsorising limits equal TRAIN-only quantiles", np.allclose(clip.hi_, from_train), "fitted inside the pipeline")
    sc = pre.named_transformers_["oth"].named_steps["sc"]
    oth = [c for c in num if c not in skew and c not in cfg["preprocessing"]["winsorize_only"]]
    add(task, "Scaler mean equals the TRAIN mean (Adults)",
        np.isclose(sc.mean_[oth.index("Adults")], sp.train.Adults.mean()),
        f"scaler {sc.mean_[oth.index('Adults')]:.4f}, train {sp.train.Adults.mean():.4f}")
    ohe = pre.named_transformers_["cat"]
    i = list(ohe.feature_names_in_).index("Agent")
    add(task, "Category levels are those seen in TRAIN (rare ones pooled)", len(ohe.categories_[i]) <= sp.train.Agent.nunique(),
        f"Agent: {len(ohe.categories_[i])} levels from train, {len(ohe.infrequent_categories_[i])} pooled as 'infrequent'")
    te_pre = make_preprocessor(num, cat, cfg, False, task=task, te_cols=["Country", "Agent"]).fit(
        sp.train[num + cat], sp.train["IsCanceled"])
    te = te_pre.named_transformers_["hc"]
    assert isinstance(te, TargetEncoder)
    add(task, "Target-encoder statistics come from TRAIN only", np.isclose(te.target_mean_, sp.train["IsCanceled"].mean()),
        f"encoder mean {te.target_mean_:.4f}, train {sp.train['IsCanceled'].mean():.4f}")
    unseen = sp.val[num + cat].head(3).copy(); unseen["Country"] = "ZZZ"; unseen["Agent"] = "99999"
    add(task, "Unseen Country / Agent level falls back to the training mean", not np.isnan(te_pre.transform(unseen)).any(), "ok")
    cnum, ccat = feature_lists(cfg, "clustering")
    clu = make_preprocessor(cnum, ccat, cfg, True, task="clustering", te_cols=["Country", "Agent"])
    add("clustering", "Clustering pipeline never contains a supervised (target) encoder",
        "hc" not in [t[0] for t in clu.transformers], "te_cols are ignored for task='clustering'")

    # ---- 6. shuffled-label sanity test --------------------------------------------------------------------
    for task in ("classification", "regression"):
        sp = ctx.splits[task]
        num, cat = feature_lists(cfg, task); tgt = cfg["tasks"][task]["target"]
        y_shuf = sp.train[tgt].sample(frac=1, random_state=seed).values
        pipe = Pipeline([("pre", make_preprocessor(num, cat, cfg, False)), ("m", _hgb(task, seed, 80))])
        pipe.fit(sp.train[num + cat], y_shuf)
        if task == "classification":
            v = roc_auc_score(sp.val[tgt], pipe.predict_proba(sp.val[num + cat])[:, 1])
            add(task, "Shuffled-label test: validation AUC about 0.5", abs(v - .5) < .05, f"AUC = {v:.3f}")
        else:
            v = r2_score(sp.val[tgt], pipe.predict(sp.val[num + cat]))
            add(task, "Shuffled-label test: validation R2 about 0 or below", v < .05, f"R2 = {v:.3f}")

    # ---- 7. what each decision costs: variants, and what leakage would be worth ---------------------------
    for task in ("classification", "regression"):
        tr, va = _split(ctx, task, 12000 if quick else 0, seed)
        rows = {}
        for variant in ("default", "strict", "unverified", "extended"):
            n_, c_ = feature_lists(cfg, task, variant)
            rows[variant] = _fit_score(task, cfg, tr, va, n_, c_, 80 if quick else 140, seed)
        metric = "AUC" if task == "classification" else "R2"
        var = pd.DataFrame({"variant": list(rows), metric: list(rows.values())})
        save_table(var, cfg, f"audit_variants_{task}", index=False)
        add(task, "Strict variant is within 0.01 of the default", bool(
            abs(var.loc[var.variant == "strict", metric].iloc[0] - var.loc[var.variant == "default", metric].iloc[0]) <= .01),
            f"default {var.loc[var.variant == 'default', metric].iloc[0]:.4f}, strict {var.loc[var.variant == 'strict', metric].iloc[0]:.4f} "
            f"(cost of dropping the columns whose timing is unverified)")

        ref = ev["evidence"][task]
        ref = [c for c in ref[(ref.delta_AUC_when_added.isna() if task == "classification" else
                               ref.delta_R2_when_added.isna()) & (ref.verdict == "legitimate")].column]
        ref_num = [c for c in ref if pd.api.types.is_numeric_dtype(tr[c])]
        ref_cat = [c for c in ref if c not in ref_num]
        base = _fit_score(task, cfg, tr, va, ref_num, ref_cat, 80 if quick else 140, seed)
        demo = {"reference (booking-time columns the evidence accepts)": base}
        verdicts = ev["evidence"][task].set_index("column").verdict
        for col in verdicts.index:
            verdict = verdicts[col]
            if verdict not in CONDEMNED:
                continue
            numeric = pd.api.types.is_numeric_dtype(tr[col]) and col != "IsCanceled"
            try:
                demo[f"+ {col} ({verdict})"] = _fit_score(task, cfg, tr, va, ref_num + ([] if not numeric else [col]),
                                                          ref_cat + ([] if numeric else [col]), 80 if quick else 140, seed)
            except Exception:
                continue
        cost = pd.DataFrame({"setting": list(demo), metric: list(demo.values())})
        cost[f"gain_vs_reference_{metric}"] = (cost[metric] - base).round(4)
        save_table(cost.sort_values(metric, ascending=False), cfg, f"audit_leak_cost_{task}", index=False)
        print(f"  [audit] {task}: variants and leak-cost tables written", flush=True)

    res = pd.DataFrame(checks)
    save_table(res, cfg, "leakage_audit_checks", index=False)
    return res, ev
