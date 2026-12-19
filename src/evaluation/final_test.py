"""Final test-set evaluation (Milestone 2): the ONE place the locked test set is read.

Order of work, per task:
  1. Load every saved candidate pipeline (baseline and tuned) from artifacts/.
  2. Score each on the VALIDATION set and pick the deployed model by a fixed rule
     (regression: lowest validation MAE; classification: highest validation ROC-AUC).
  3. Unlock the test set once, score every candidate on it, lock it again.
The test numbers never influence which model is selected. A results file that already exists blocks a
second run unless --force is given, so the test set is not inspected repeatedly.
"""
import json
from datetime import date

import joblib
import pandas as pd

from src.common import ROOT, artifacts_dir
from src.evaluation.metrics import classification_metrics, confusion, regression_metrics

SKIP = ("_pca", "_lda", "_original")                       # dimensionality-reduction experiments, not deployable models
RULE = {"regression": ("val_MAE", True, "lowest validation MAE"),
        "classification": ("val_ROC_AUC", False, "highest validation ROC-AUC")}   # (column, lower_is_better, text)


def _task_of(stem):
    # "classification_logistic_regression_baseline" contains the word "regression": check classification first
    return "classification" if "classification" in stem else "regression" if "regression" in stem else None


def _columns(model):
    for attr in ("feature_names_in_", "feature_names_"):
        cols = getattr(model, attr, None)
        if cols is not None:
            return list(cols)
    return None


def _predict(model, task, X):
    return model.predict_proba(X)[:, 1] if task == "classification" else model.predict(X)


def _score(task, y, p):
    return regression_metrics(y, p) if task == "regression" else classification_metrics(y, p)


def run_final_test(ctx, cfg, task, force=False):
    out_dir = ROOT / "outputs" / "tables" / "models" / task
    out_dir.mkdir(parents=True, exist_ok=True)
    result_path = out_dir / f"final_test_results_{task}.csv"
    if result_path.exists() and not force:
        raise SystemExit(f"{result_path.name} already exists: the test set was already evaluated. "
                         f"Re-run with --force only to regenerate the same decisions, never to choose a model.")

    sp, target = ctx.splits[task], cfg["tasks"][task]["target"]
    col, lower_better, rule_text = RULE[task]

    # 1-2. validation scores and the selection (test set not touched yet)
    models, rows = {}, []
    for f in sorted(artifacts_dir(cfg).rglob("*.joblib")):
        if _task_of(f.stem) != task or any(k in f.stem for k in SKIP):
            continue
        model = joblib.load(f)
        if isinstance(model, dict) and "pipeline" in model:   # the MLP tuner saves a bundle, not a bare pipeline
            model = model["pipeline"]
        cols = _columns(model)
        if cols is None or any(c not in sp.val.columns for c in cols):
            print(f"  [skip] {f.name}: cannot tell which input columns it expects")
            continue
        m = _score(task, sp.val[target], _predict(model, task, sp.val[cols]))
        models[f.stem] = (model, cols)
        rows.append({"model": f.stem, "artifact": f.relative_to(ROOT).as_posix(),
                     **{f"val_{k}": v for k, v in m.items()}})
    if not rows:
        raise SystemExit(f"No saved {task} pipelines in artifacts/. Run the train and tune commands first.")
    table = pd.DataFrame(rows).sort_values(col, ascending=lower_better).reset_index(drop=True)
    selected = table.loc[0, "model"]
    print(f"[{task}] selected by {rule_text} on validation: {selected}")

    # 3. the single, deliberate read of the test set
    sp.test_locked = False
    try:
        test = sp.test
    finally:
        sp.test_locked = True
    test_rows, test_pred = {}, {}
    for name in table["model"]:
        model, cols = models[name]
        p = _predict(model, task, test[cols])
        test_pred[name] = p
        test_rows[name] = {f"test_{k}": v for k, v in _score(task, test[target], p).items()}
    table = pd.concat([table, pd.DataFrame([test_rows[n] for n in table["model"]])], axis=1)
    table.insert(2, "selected", table["model"] == selected)
    table.to_csv(result_path, index=False)

    if task == "classification":
        cm = confusion(test[target], test_pred[selected])
        pd.DataFrame(cm, index=["actual_0", "actual_1"], columns=["pred_0", "pred_1"]).to_csv(
            out_dir / "confusion_matrix_test_selected.csv")

    # selected_models.json: what the app should load, and why
    sel_path = ROOT / "outputs" / "tables" / "models" / "selected_models.json"
    sel = json.loads(sel_path.read_text()) if sel_path.exists() else {}
    best = table[table.selected].iloc[0]
    sel[task] = {"model": selected, "artifact": best["artifact"], "rule": rule_text,
                 "validation": {c: float(best[c]) for c in table.columns if c.startswith("val_")},
                 "test": {c: float(best[c]) for c in table.columns if c.startswith("test_")},
                 "evaluated_on": date.today().isoformat(), "test_rows": int(len(test))}
    sel_path.write_text(json.dumps(sel, indent=2))
    show = ["model", "selected", col, col.replace("val_", "test_")]
    print(table[show].round(4).to_string(index=False))
    print(f"  written: {result_path.relative_to(ROOT)}")
    return table