"""Finish the MLP-tuning outputs that were cut off by the crash: best-params record, confusion matrices, figures.

Uses the artifacts and the Optuna study that are already on disk. It does NOT search and does NOT retrain the
ensemble, so it takes a couple of minutes instead of the full finalization.

Run from the project root:   python finish_mlp.py
"""
import json
import warnings

warnings.filterwarnings("ignore")

import joblib
import pandas as pd

from src.classification.mlp import params_to_mlp_kwargs
from src.common import ROOT, artifacts_dir, load_config, save_table
from src.context import build_context
from src.evaluation.metrics import confusion
from src.features.builders import feature_lists
from src.output_layout import table_path
from src.tuning.mlp_tuning import (make_study, _fig_history, _fig_importance,
                                   _fig_loss, _fig_slices, _fig_threshold, _fig_val_curves)

TASK = "classification"
THR = 0.5

cfg = load_config()
ctx = build_context(cfg)
sp = ctx.splits[TASK]
num, cat = feature_lists(cfg, TASK)
Xva, yva = sp.val[num + cat], sp.val["IsCanceled"]

base_pipe = joblib.load(artifacts_dir(cfg) / f"{TASK}_mlp_baseline.joblib")
one_pipe = joblib.load(artifacts_dir(cfg) / f"{TASK}_mlp_tuned_1seed.joblib")
bundle = joblib.load(artifacts_dir(cfg) / f"{TASK}_mlp_tuned_bundle.joblib")
ens_pipe, params = bundle["pipeline"], bundle["params"]

base_p = base_pipe.predict_proba(Xva)[:, 1]
ens_p = ens_pipe.predict_proba(Xva)[:, 1]

study = make_study(cfg)
trials = study.trials_dataframe()
trials["state"] = trials["state"].astype(str).str.replace("TrialState.", "", regex=False)
n_done = int(sum(tr.state.name in ("COMPLETE", "PRUNED") for tr in study.trials))
n_pruned = int(sum(tr.state.name == "PRUNED" for tr in study.trials))

t = cfg["tuning"]["mlp"]
record = {"search_metric": t["metric"], "best_cv_value": float(study.best_value),
          "n_trials_finished": n_done, "n_pruned": n_pruned, "params": params,
          "hidden_layer_sizes": list(params_to_mlp_kwargs(params, t["max_iter"])["hidden_layer_sizes"]),
          "max_iter": t["max_iter"], "n_seeds_final": t["n_seeds_final"],
          "decision_threshold": THR, "random_seed": cfg["project"]["seed"]}
bp = table_path("mlp_best_params", cfg) or (ROOT / cfg["paths"]["outputs"] / "tables" / "mlp_best_params.json")
bp.parent.mkdir(parents=True, exist_ok=True)
with open(bp, "w") as f:
    json.dump(record, f, indent=2)
print("wrote", bp, flush=True)

for name, p_ in (("mlp_baseline", base_p), ("mlp_tuned", ens_p)):
    save_table(pd.DataFrame(confusion(yva, p_, THR), index=["actual_0", "actual_1"],
                            columns=["pred_0", "pred_1"]), cfg, f"confusion_matrix_val_{name}")
print("wrote the two confusion matrices", flush=True)

_fig_history(trials, cfg)
_fig_importance(study, cfg)
_fig_slices(trials, cfg)
_fig_val_curves(yva, base_p, ens_p, cfg)
_fig_threshold(yva, ens_p, cfg)
_fig_loss(base_pipe, one_pipe, cfg)
print("wrote the six figures - done", flush=True)
