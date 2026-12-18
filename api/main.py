"""HotelMind API. Run from the project root:  uvicorn api.main:app --reload --port 8000"""
import json, os, sys
from functools import lru_cache
from pathlib import Path
import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from api.results import catalog, locate, records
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
           if task_of(p.stem) in ("regression", "classification") and not any(k in p.stem for k in ("_pca", "_lda", "_original"))]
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


@app.get("/api/models/{mid}/insight")
def insight(mid: str):
    p = load(mid); est = p.steps[-1][1] if hasattr(p, "steps") else p
    try: names = p[:-1].get_feature_names_out()
    except Exception: names = None
    imp = getattr(est, "feature_importances_", None)
    if imp is None and hasattr(est, "coef_"): imp = np.abs(np.ravel(est.coef_))
    top = []
    if imp is not None:
        for i in np.argsort(imp)[::-1][:15]:
            top.append(dict(feature=str(names[i]) if names is not None and len(names) == len(imp) else f"f{i}", value=float(imp[i])))
    return dict(steps=flat(p), estimator=type(est).__name__, params=short(est), importances=top)

@app.get("/api/selected")
def selected_info():
    try:
        p = locate(TAB, "models/selected_models.json")
        return json.loads(p.read_text(encoding="utf-8")) if p else {}
    except (OSError, ValueError): return {}

@app.get("/api/tables")
def tables(): return sorted(p.relative_to(TAB).as_posix() for p in TAB.rglob("*.csv"))


@app.get("/api/tables/{name:path}")
def table(name: str):
    f = locate(TAB, name)
    if f is None or f.suffix.lower() != ".csv": raise HTTPException(404, f"Result not found: {name}")
    return records(f)[:10000]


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
