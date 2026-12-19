"""HotelMind API. Run from the project root:  uvicorn api.main:app --reload --port 8000"""
import json, os, sys
from functools import lru_cache
from pathlib import Path
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from api.results import catalog, is_hidden, locate, records
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, mean_absolute_error, mean_squared_error,
                             precision_score, r2_score, recall_score, roc_auc_score, roc_curve)

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(ROOT))  # lets the API import your own src/ package
ART, TAB, FIG, RAW = ROOT / "artifacts", ROOT / "outputs/tables", ROOT / "outputs/figures", ROOT / "data/H2.csv"
TARGET = {"regression": "ADR", "classification": "IsCanceled"}
BEST = {}  # optional manual override, e.g. {"regression": "reg_hgb"}
SEL = TAB / "models/selected_models.json"  # written by `python main.py evaluate`: the model chosen on validation, and why


def selected(t):
    try: return selected_info()[t]["model"]
    except Exception: return None

DEFAULTS = {"IsCanceled": 0, "LeadTime": 60, "ArrivalDateYear": 2017, "ArrivalDateMonth": "July", "ArrivalDateWeekNumber": 27, "ArrivalDateDayOfMonth": 15,
            "StaysInWeekendNights": 1, "StaysInWeekNights": 2, "Adults": 2, "Children": 0, "Babies": 0, "Meal": "BB", "Country": "PRT", "MarketSegment": "Online TA",
            "DistributionChannel": "TA/TO", "IsRepeatedGuest": 0, "PreviousCancellations": 0, "PreviousBookingsNotCanceled": 0, "ReservedRoomType": "A",
            "AssignedRoomType": "A", "BookingChanges": 0, "DepositType": "No Deposit", "Agent": "NULL", "Company": "NULL", "DaysInWaitingList": 0,
            "CustomerType": "Transient", "ADR": 0, "RequiredCarParkingSpaces": 0, "TotalOfSpecialRequests": 0, "ReservationStatus": "Check-Out",
            "ReservationStatusDate": "2017-07-17"}  # placeholders for columns a form/CSV omits; none of the post-booking ones is a model input


def prepare(df):
    """Raw H2 rows -> model-ready columns, using the project's own clean() and add_features() (same code as training)."""
    from src.data.loader import clean
    from src.features.builders import add_features
    df = df.copy()
    for k, v in DEFAULTS.items():
        if k not in df: df[k] = v
    return add_features(clean(df[list(DEFAULTS)])[0])


app = FastAPI(title="HotelMind API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
FIG.mkdir(parents=True, exist_ok=True)
app.mount("/figures", StaticFiles(directory=FIG), name="figures")


def task_of(s):
    s = s.lower()
    if any(k in s for k in ("kmeans", "cluster", "birch", "gmm")): return "clustering"
    if any(k in s for k in ("cls", "class", "cancel")): return "classification"
    if "reg" in s or "adr" in s: return "regression"


def _score(i, t):
    try:
        d = pd.read_csv(TAB / f"models/{t}/baseline_{t}_results.csv"); col = "val_ROC_AUC" if t == "classification" else "val_R2"
        return max([float(r[col]) for _, r in d.iterrows() if str(r["model"]) in i] or [0])
    except Exception: return 0


@app.get("/api/models")
def models():
    out = [{"id": p.stem, "task": task_of(p.stem)} for p in sorted(ART.rglob("*.joblib"))
           if task_of(p.stem) in ("regression", "classification")
           and not any(k in p.stem for k in ("_pca", "_lda", "_original", "_benchmark"))
           and not is_hidden(task_of(p.stem), p.stem)]
    for t in {m["task"] for m in out}:
        ids = [m["id"] for m in out if m["task"] == t]
        b = BEST.get(t) or selected(t) or max(ids, key=lambda i: _score(i, t))  # the evaluate command's choice; else best baseline validation score
        for m in out:
            if m["task"] == t: m["best"] = m["id"] == b
    return out


@lru_cache(maxsize=16)
def load(mid):
    f = next(ART.rglob(f"{mid}.joblib"), None)          # artifacts/ itself or a subfolder such as artifacts/models/
    if f is None: raise HTTPException(404, f"No artifact {mid}")
    return joblib.load(f)


def short(o):
    if not hasattr(o, "get_params"): return {}
    ok = lambda v: isinstance(v, (int, float, str, bool, type(None)))
    return {k: (str(v) if isinstance(v, float) and not np.isfinite(v) else v) for k, v in list(o.get_params(deep=False).items()) if ok(v)}


def cols(c):
    try: return [str(x) for x in list(c)][:40]
    except Exception: return [str(c)]


def flat(o, pre=""):
    if hasattr(o, "steps"): return [x for n, s in o.steps for x in flat(s, f"{pre}{n} › ")]
    if hasattr(o, "transformers_"):
        r = []
        for n, t, c in o.transformers_:
            if isinstance(t, str): r.append(dict(name=pre + n, type=t, cols=cols(c), params={}))
            else: r += [dict(x, cols=x["cols"] or cols(c)) for x in flat(t, f"{pre}{n} › ")]
        return r
    return [dict(name=pre[:-3] or type(o).__name__, type=type(o).__name__, cols=[], params=dict(list(short(o).items())[:8]))]


def _visual_payload(est, names):
    etype = type(est).__name__
    fname = lambda i: str(names[i]) if names is not None and i < len(names) else f"f{i}"
    if hasattr(est, "coefs_") and hasattr(est, "intercepts_"):
        layers = [int(est.coefs_[0].shape[0])] + [int(c.shape[1]) for c in est.coefs_]
        # Sample up to 12 nodes per layer for crisp interactive rendering
        cap = 12
        sampled_idx = []
        for sz in layers:
            if sz <= cap:
                sampled_idx.append(list(range(sz)))
            else:
                sampled_idx.append(np.linspace(0, sz - 1, cap, dtype=int).tolist())
        nodes = []
        for li, idxs in enumerate(sampled_idx):
            for ni, orig_i in enumerate(idxs):
                bias = float(est.intercepts_[li - 1][orig_i]) if li > 0 and orig_i < len(est.intercepts_[li - 1]) else 0.0
                label = fname(orig_i) if li == 0 else (f"H{li}.{orig_i}" if li < len(layers) - 1 else "Output")
                nodes.append(dict(layer=li, idx=ni, orig=int(orig_i), label=label, bias=round(bias, 4)))
        edges = []
        for li, wmat in enumerate(est.coefs_):
            src_idxs, dst_idxs = sampled_idx[li], sampled_idx[li + 1]
            max_w = float(np.max(np.abs(wmat[np.ix_(src_idxs, dst_idxs)]))) or 1.0
            for si, s_orig in enumerate(src_idxs):
                for di, d_orig in enumerate(dst_idxs):
                    w = float(wmat[s_orig, d_orig])
                    edges.append(dict(layer=li, src=si, dst=di, w=round(w, 4), norm=round(abs(w) / max_w, 3)))
        return dict(
            kind="mlp",
            layers=layers,
            activation=getattr(est, "activation", "relu"),
            solver=getattr(est, "solver", "adam"),
            alpha=float(getattr(est, "alpha", 0.0001)),
            learning_rate_init=float(getattr(est, "learning_rate_init", 0.001)),
            n_iter=int(getattr(est, "n_iter_", 0)),
            loss=float(getattr(est, "loss_", 0.0)) if getattr(est, "loss_", None) is not None else None,
            nodes=nodes,
            edges=edges,
        )
    if hasattr(est, "tree_"):
        tr = est.tree_
        t_nodes = []
        def walk(nid, depth):
            if depth > 3 or nid < 0 or len(t_nodes) >= 15:
                return
            feat = int(tr.feature[nid])
            is_leaf = feat < 0
            val = float(np.ravel(tr.value[nid])[-1])
            t_nodes.append(dict(
                id=int(nid), depth=depth, is_leaf=is_leaf,
                feature="Leaf" if is_leaf else fname(feat),
                threshold=None if is_leaf else round(float(tr.threshold[nid]), 3),
                samples=int(tr.n_node_samples[nid]),
                value=round(val, 3),
                left=int(tr.children_left[nid]) if not is_leaf else -1,
                right=int(tr.children_right[nid]) if not is_leaf else -1,
            ))
            if not is_leaf and depth < 3:
                walk(int(tr.children_left[nid]), depth + 1)
                walk(int(tr.children_right[nid]), depth + 1)
        walk(0, 0)
        return dict(kind="tree", depth=int(est.get_depth()), leaves=int(est.get_n_leaves()), total_nodes=int(tr.node_count), nodes=t_nodes)
    if any(k in etype.lower() for k in ("xgb", "catboost", "forest", "boosting")):
        return dict(
            kind="ensemble",
            estimator=etype,
            n_estimators=int(getattr(est, "n_estimators", getattr(est, "tree_count_", 100))),
            max_depth=getattr(est, "max_depth", getattr(est, "depth", None)),
            learning_rate=getattr(est, "learning_rate", None),
        )
    if hasattr(est, "coef_"):
        c = np.ravel(est.coef_)
        order = np.argsort(np.abs(c))[::-1][:12]
        signed = [dict(feature=fname(int(i)), coef=round(float(c[i]), 4)) for i in order]
        intercept = float(np.ravel(getattr(est, "intercept_", [0.0]))[0])
        return dict(kind="linear", estimator=etype, intercept=round(intercept, 4), n_features=int(len(c)), weights=signed)
    if hasattr(est, "support_vectors_") or "knn" in etype.lower() or "neighbors" in etype.lower():
        sv_pts = []
        n_sup = int(len(est.support_vectors_)) if hasattr(est, "support_vectors_") else None
        bounded_sv = None
        if hasattr(est, "support_vectors_") and n_sup:
            sv = est.support_vectors_
            dc = np.ravel(est.dual_coef_) if hasattr(est, "dual_coef_") else np.zeros(n_sup)
            c_val = float(getattr(est, "C", 1.0))
            bounded_sv = int(np.sum(np.abs(np.abs(dc) - c_val) < 1e-4))
            # Pick 2 most variant coordinates of support vectors for a deterministic 2D view
            stds = np.std(sv, axis=0)
            top2 = np.argsort(stds)[::-1][:2]
            idx = np.linspace(0, n_sup - 1, min(90, n_sup), dtype=int)
            x_raw, y_raw = sv[idx, top2[0]], sv[idx, top2[1]]
            xr = (x_raw - x_raw.mean()) / (x_raw.std() or 1.0)
            yr = (y_raw - y_raw.mean()) / (y_raw.std() or 1.0)
            for j, orig_j in enumerate(idx):
                a = float(dc[orig_j]) if orig_j < len(dc) else 0.0
                sv_pts.append(dict(
                    x=round(float(np.clip(xr[j], -2.6, 2.6)), 3),
                    y=round(float(np.clip(yr[j], -2.6, 2.6)), 3),
                    alpha=round(a, 4),
                    bounded=bool(abs(abs(a) - c_val) < 1e-4),
                ))
        return dict(
            kind="kernel",
            estimator=etype,
            is_regression=("svr" in etype.lower() or "regressor" in etype.lower()),
            n_support=n_sup,
            n_support_by_class=[int(x) for x in est.n_support_] if hasattr(est, "n_support_") else None,
            bounded_sv=bounded_sv,
            n_neighbors=int(getattr(est, "n_neighbors", 0)) or None,
            kernel=getattr(est, "kernel", None),
            C=float(getattr(est, "C", 1.0)) if hasattr(est, "C") else None,
            gamma=str(getattr(est, "gamma", "")) or None,
            gamma_val=round(float(getattr(est, "_gamma", 0.0)), 6) if hasattr(est, "_gamma") else None,
            epsilon=float(getattr(est, "epsilon", 0.0)) if hasattr(est, "epsilon") else None,
            intercept=round(float(np.ravel(getattr(est, "intercept_", [0.0]))[0]), 4),
            sv_points=sv_pts,
        )
    return dict(kind="generic", estimator=etype)


@app.get("/api/models/{mid}/insight")
def insight(mid: str):
    p = load(mid); est = p.steps[-1][1] if hasattr(p, "steps") else p
    try: names = p[:-1].get_feature_names_out()
    except Exception: names = None
    while hasattr(est, "regressor_") or hasattr(est, "estimators_") or hasattr(est, "models_"):
        if hasattr(est, "regressor_"):
            est = est.regressor_
        elif hasattr(est, "estimators_") and est.estimators_:
            est = est.estimators_[0]
        elif hasattr(est, "models_") and est.models_:
            est = est.models_[0]
        else:
            break
        if hasattr(est, "steps"):
            if names is None:
                try: names = est[:-1].get_feature_names_out()
                except Exception: pass
            est = est.steps[-1][1]
    imp = getattr(est, "feature_importances_", None)
    if imp is None and hasattr(est, "coef_"): imp = np.abs(np.ravel(est.coef_))
    top = []
    if imp is not None:
        for i in np.argsort(imp)[::-1][:15]:
            top.append(dict(feature=str(names[i]) if names is not None and len(names) == len(imp) else f"f{i}", value=float(imp[i])))
    return dict(steps=flat(p), estimator=type(est).__name__, params=short(est), importances=top, visual=_visual_payload(est, names))

@app.get("/api/selected")
def selected_info():
    try:
        p = locate(TAB, "models/selected_models.json")
        return json.loads(p.read_text(encoding="utf-8")) if p else {}
    except (OSError, ValueError): return {}

@app.get("/api/tables")
def tables():
    hidden_cm = {"confusion_matrix_val_dummy_prior.csv", "confusion_matrix_val_gaussian_nb.csv", "confusion_matrix_val_hist_gradient_boosting.csv"}
    return sorted(p.relative_to(TAB).as_posix() for p in TAB.rglob("*.csv") if p.name not in hidden_cm)


@app.get("/api/tables/{name:path}")
def table(name: str):
    f = locate(TAB, name)
    if f is None or f.suffix.lower() != ".csv": raise HTTPException(404, f"Result not found: {name}")
    rows = records(f)[:10000]
    low_name = f.name.lower()
    t = "regression" if "regression" in low_name or "mae" in low_name else "classification" if ("classification" in low_name or "dimred" in low_name) else None
    if t and rows and "model" in rows[0]:
        rows = [r for r in rows if not is_hidden(t, r.get("model", "")) and "benchmark" not in str(r.get("model", "")).lower()]
    return rows


@app.get("/api/results")
def results():
    return catalog(TAB, models())


@app.get("/api/status")
def status():
    return dict(raw_available=RAW.is_file(), artifacts=len(models()),
                final_test={t: bool(locate(TAB, f"final_test_results_{t}.csv")) for t in TARGET})


@app.get("/api/plots/{name:path}")
def plot(name: str):
    p = locate(ROOT / "outputs" / "plot_data", str(Path(name).with_suffix(".json")))
    if p is None: raise HTTPException(404, "Interactive plot data not exported yet")
    return json.loads(p.read_text(encoding="utf-8"))



@app.get("/api/figures")
def figures(): return [dict(name=p.relative_to(FIG).as_posix(), url="/figures/" + p.relative_to(FIG).as_posix()) for p in sorted(FIG.rglob("*")) if p.suffix.lower() in (".png", ".jpg", ".jpeg", ".svg")]


@lru_cache(maxsize=1)
def raw():
    d = pd.read_csv(RAW)
    try:
        from src.data.loader import clean
        return clean(d)[0]
    except Exception:
        d.columns = d.columns.str.strip(); return d.apply(lambda s: s.str.strip() if s.dtype == object else s)


@app.get("/api/dataset")
def dataset():
    if not RAW.is_file():
        overview = records(locate(TAB, "data_analysis/dataset_overview.csv"))
        info = {next(iter(r.values())): r["value"] for r in overview}
        missing = records(locate(TAB, "data_analysis/missing_values.csv"))
        profile = records(locate(TAB, "data_analysis/variable_profile.csv"))
        return dict(rows=int(info["rows"]), cols=int(info["source_columns"]), duplicates=None,
                    cancel_rate=None, columns=[r["column"] for r in profile],
                    missing=[dict(column=next(iter(r.values())), missing=r["missing_n"]) for r in missing],
                    source="saved data analysis tables", raw_available=False)
    d = raw(); m = d.isna().sum().sort_values(ascending=False); cols = [c for c in d.columns if c not in ("ArrivalDate", "StatusDate", "is_duplicate")]
    dup = int(d["is_duplicate"].sum()) if "is_duplicate" in d else int(d.duplicated().sum())
    return dict(rows=len(d), cols=len(cols), duplicates=dup, cancel_rate=float(d["IsCanceled"].mean()), columns=cols,
                missing=[dict(column=k, missing=int(v)) for k, v in m.head(8).items()])


@app.get("/api/eda/{col}")
def eda(col: str):
    if not RAW.is_file(): raise HTTPException(404, "Add data/H2.csv for live column distributions.")
    d = raw()
    if col not in d: raise HTTPException(404)
    k = pd.cut(d[col], 12).astype(str) if pd.api.types.is_numeric_dtype(d[col]) and d[col].nunique() > 20 else d[col].astype(str)
    g = d.groupby(k).agg(count=("IsCanceled", "size"), cancel_rate=("IsCanceled", "mean"), mean_adr=("ADR", "mean")).reset_index()
    g.columns = ["value", "count", "cancel_rate", "mean_adr"]
    return g.round(3).sort_values("count", ascending=False).head(25).to_dict("records")


def score(mid, df):
    p = load(mid); df = prepare(df)
    names = getattr(p, "feature_names_in_", None)
    if names is None: names = getattr(p, "feature_names_", None)
    if names is not None: df = df.reindex(columns=list(names))
    if names is not None and hasattr(p, "get_cat_feature_indices"):
        from src.regression.CatBoostRegressor import prepare_catboost_data
        df = prepare_catboost_data(df, [list(names)[i] for i in p.get_cat_feature_indices()])
    if task_of(mid) == "classification" and hasattr(p, "predict_proba"): return p.predict_proba(df)[:, 1]
    return p.predict(df)


class One(BaseModel):
    model: str
    features: dict


@app.post("/api/predict")
def predict(b: One):
    v = score(b.model, pd.DataFrame([b.features]))[0]
    return dict(task=task_of(b.model), value=float(v))


def evaluate(t, y, p):
    ok = ~pd.isna(y); y, p = np.asarray(y)[ok].astype(float), np.asarray(p)[ok]
    if t == "regression":
        h, e = np.histogram(y - p, 20); i = np.random.default_rng(0).choice(len(y), min(300, len(y)), replace=False)
        return dict(metrics=dict(MAE=mean_absolute_error(y, p), RMSE=float(np.sqrt(mean_squared_error(y, p))), R2=r2_score(y, p)),
                    scatter=[dict(a=float(y[j]), p=float(p[j])) for j in i], hist=[dict(bin=round(float(e[j]), 1), count=int(h[j])) for j in range(20)])
    yi, yp = y.astype(int), (p >= .5).astype(int); fpr, tpr, _ = roc_curve(yi, p); k = np.linspace(0, len(fpr) - 1, min(60, len(fpr))).astype(int)
    return dict(metrics=dict(Accuracy=accuracy_score(yi, yp), Precision=precision_score(yi, yp, zero_division=0), Recall=recall_score(yi, yp, zero_division=0),
                             F1=f1_score(yi, yp, zero_division=0), AUC=roc_auc_score(yi, p)),
                roc=[dict(fpr=float(fpr[j]), tpr=float(tpr[j])) for j in k], cm=confusion_matrix(yi, yp, labels=[0, 1]).tolist())


@app.post("/api/predict/csv")
async def predict_csv(model: str = Form(...), file: UploadFile = File(...)):
    df = pd.read_csv(file.file, skipinitialspace=True); df.columns = df.columns.str.strip()
    t = task_of(model); p = score(model, df.copy()); out = dict(task=t, n=len(df), predictions=[float(x) for x in p], actual=None, metrics=None)
    if t == "clustering": out["counts"] = pd.Series(p).astype(int).value_counts().sort_index().to_dict()
    elif TARGET[t] in df:
        y = pd.to_numeric(df[TARGET[t]], errors="coerce"); out["actual"] = [None if pd.isna(v) else float(v) for v in y]
        try: out.update(evaluate(t, y.values, p))
        except Exception as e: out["warning"] = str(e)
    return out
