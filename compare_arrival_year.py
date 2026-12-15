#!/usr/bin/env python3
"""Paired check: does ArrivalDateYear help the ADR linear model? Both arms, side by side.

    python compare_arrival_year.py

Arm 1 is the model the project ships: config.yaml gives LinearRegression the numeric arrival year through
`tasks.regression.model_additions`. Arm 2 removes that one column and runs the same code, so the two numbers are paired:
same rows, same temporal split, same preprocessing, one input different. Nothing is written under outputs/, no other model
is touched, and the locked test window is never read.

Why the comparison is kept: the gain is real on the validation window, but it comes from April alone (January to March get
worse), so the year is a disclosed trade-off rather than a free improvement. Section 5.2 and Section 6.4 of the report
quote these numbers; the per-month rows are the evidence behind that caveat.
"""
import copy

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.common import load_config
from src.context import build_context
from src.evaluation.runner import build_pipeline
from src.features.builders import model_feature_lists

TASK, MODEL, TARGET = "regression", "linear_regression", "ADR"


def run_arm(ctx, cfg):
    """Fit the linear ADR pipeline for one configuration and score validation overall and per calendar month."""
    sp = ctx.splits[TASK]
    num, cat = model_feature_lists(cfg, TASK, MODEL)
    cols = num + cat
    pipe = build_pipeline(TASK, MODEL, cfg).fit(sp.train[cols], sp.train[TARGET])
    pred = pipe.predict(sp.val[cols])
    y = sp.val[TARGET].to_numpy()
    month = sp.val.ArrivalDate.dt.month.to_numpy()
    rows = []
    for label, mask in [("all validation", np.ones(len(y), bool)),
                        ("months 1-3", month <= 3)] + \
                       [(f"month {m}", month == m) for m in sorted(set(month))]:
        rows.append({"period": label, "bookings": int(mask.sum()),
                     "R2": r2_score(y[mask], pred[mask]),
                     "MAE": mean_absolute_error(y[mask], pred[mask]),
                     "RMSE": float(np.sqrt(mean_squared_error(y[mask], pred[mask])))})
    return cols, pd.DataFrame(rows)


def main():
    cfg = load_config()
    ctx = build_context(cfg)

    cfg_no_year = copy.deepcopy(cfg)
    cfg_no_year["tasks"][TASK].pop("model_additions", None)          # arm 2: same code, one column fewer

    with_year = run_arm(ctx, cfg)
    without_year = run_arm(ctx, cfg_no_year)

    added = set(with_year[0]) - set(without_year[0])
    removed = set(without_year[0]) - set(with_year[0])
    if added != {"ArrivalDateYear"} or removed:
        raise SystemExit(f"the two arms must differ in ArrivalDateYear only, got added={added} removed={removed}")

    print(f"linear regression on ADR: {len(without_year[0])} inputs without the year, {len(with_year[0])} with it")
    print("validation window only; the locked test set is never read\n")
    table = without_year[1].merge(with_year[1], on=["period", "bookings"], suffixes=("_no_year", "_with_year"))
    table["d_R2"] = table.R2_with_year - table.R2_no_year
    table["d_MAE"] = table.MAE_with_year - table.MAE_no_year
    print(table.round(3).to_string(index=False))

    a = table[table.period == "all validation"].iloc[0]
    print(f"\noverall: R2 {a.R2_no_year:.3f} -> {a.R2_with_year:.3f} ({a.d_R2:+.3f}); "
          f"MAE {a.MAE_no_year:.3f} -> {a.MAE_with_year:.3f} ({a.d_MAE:+.3f})")
    jan_mar = table[table.period == "months 1-3"].iloc[0]
    april = table[table.period == "month 4"].iloc[0]
    print(f"January-March: MAE {jan_mar.MAE_no_year:.3f} -> {jan_mar.MAE_with_year:.3f} (worse)")
    print(f"April: MAE {april.MAE_no_year:.3f} -> {april.MAE_with_year:.3f} (better)")
    print("\nThe whole overall gain is April. Report it with that caveat, and re-train as new years arrive.")


if __name__ == "__main__":
    main()
