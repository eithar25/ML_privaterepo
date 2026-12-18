"""Export in-sample scores from existing fitted pipelines; never read the test split.

Run from project root: python -m api.export_train_scores --task all
"""
import argparse

import joblib
import pandas as pd

from src.common import ROOT, artifacts_dir, load_config
from src.context import build_context
from src.evaluation.final_test import SKIP, _columns, _predict, _score, _task_of


def export(task="all"):
    cfg = load_config()
    # The train frame is constructed by the same data preparation as training.
    # Force the context's test lock on regardless of local config; no test access.
    cfg["split"]["test_locked"] = True
    ctx = build_context(cfg)
    for t in ("classification", "regression"):
        if task not in ("all", t):
            continue
        train = ctx.splits[t].train
        target = cfg["tasks"][t]["target"]
        rows = []
        for f in sorted(artifacts_dir(cfg).rglob("*.joblib")):
            if _task_of(f.stem) != t or any(k in f.stem for k in SKIP):
                continue
            try:
                model = joblib.load(f)
                cols = _columns(model)
                if cols is None or any(c not in train.columns for c in cols):
                    raise ValueError("Cannot resolve trained feature columns")
                X = train[cols]
                if hasattr(model, "get_cat_feature_indices"):
                    from src.regression.CatBoostRegressor import prepare_catboost_data
                    X = prepare_catboost_data(X, [cols[i] for i in model.get_cat_feature_indices()])
                pred = _predict(model, t, X)
                scores = _score(t, train[target], pred)
                rows.append({"model": f.stem, "train_rows": len(train),
                             "artifact": f.relative_to(ROOT).as_posix(),
                             **{"train_" + k: v for k, v in scores.items()}})
            except Exception as exc:
                print(f"[skip] {f.name}: {exc}")
        if not rows:
            print(f"No usable saved {t} artifacts. No scores written.")
            continue
        path = ROOT / "outputs/tables/models" / t / f"train_scores_{t}.csv"
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"Wrote {path.relative_to(ROOT)} ({len(rows)} pipelines)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["all", "classification", "regression"], default="all")
    export(parser.parse_args().task)
