"""Save numeric matplotlib artists as optional dashboard sidecars.
No model or dataset access: all values are already present on the figure.
"""
import json
import numpy as np
from matplotlib.collections import PathCollection, LineCollection, QuadMesh
from matplotlib.container import BarContainer


def _text(text):
    return str(text) if text and not str(text).startswith("_") else ""


def _num(v):
    try:
        n = float(v)
        return n if np.isfinite(n) else None
    except (TypeError, ValueError):
        return str(v)


def _points(x, y, maximum=6000):
    x, y = np.asarray(x).ravel(), np.asarray(y).ravel()
    count = min(len(x), len(y))
    idx = np.linspace(0, count-1, min(maximum, count), dtype=int) if count else []
    return [{"x": _num(x[i]), "y": _num(y[i])} for i in idx]


def export_figure(fig, path):
    panels = []
    for ax in fig.axes:
        if getattr(ax, "_colorbar", None) is not None:
            continue
        series = []
        panel = dict(title=ax.get_title(), xlabel=ax.get_xlabel(), ylabel=ax.get_ylabel(), series=series)
        for i, line in enumerate(ax.lines):
            data = _points(line.get_xdata(orig=False), line.get_ydata(orig=False))
            if data:
                series.append(dict(kind="line", label=_text(line.get_label()) or f"Line {i+1}", points=data))
        for i, container in enumerate(ax.containers):
            if not isinstance(container, BarContainer):
                continue
            horiz = container.orientation == "horizontal"
            ticks = ax.get_yticks() if horiz else ax.get_xticks()
            labels = [t.get_text() for t in (ax.get_yticklabels() if horiz else ax.get_xticklabels())]
            points = []
            for bar in container.patches:
                x = bar.get_y()+bar.get_height()/2 if horiz else bar.get_x()+bar.get_width()/2
                label = labels[int(np.argmin(abs(ticks-x)))] if len(ticks) and len(labels)==len(ticks) and abs(ticks[np.argmin(abs(ticks-x))]-x)<.4 else str(round(x,4))
                points.append(dict(x=label or str(round(x,4)), y=_num(bar.get_width() if horiz else bar.get_height())))
            if points:
                series.append(dict(kind="bar", label=_text(container.get_label()) or f"Bars {i+1}", points=points))
        for i, collection in enumerate(ax.collections):
            if isinstance(collection, PathCollection):
                coords = np.asarray(collection.get_offsets())
                if coords.ndim == 2 and coords.shape[1] == 2 and len(coords):
                    series.append(dict(kind="scatter", label=_text(collection.get_label()) or f"Points {i+1}", points=_points(coords[:,0],coords[:,1])))
            elif isinstance(collection, LineCollection):
                for j, seg in enumerate(collection.get_segments()[:300]):
                    seg = np.asarray(seg)
                    if seg.ndim==2 and seg.shape[1]==2 and len(seg):
                        series.append(dict(kind="line", label=f"Branch {i+1}.{j+1}", points=_points(seg[:,0],seg[:,1])))
            elif isinstance(collection, QuadMesh):
                a = np.asarray(collection.get_array())
                if a.ndim == 2:
                    panel["matrix"] = dict(values=[[_num(v) for v in row] for row in a], xlabels=[t.get_text() for t in ax.get_xticklabels()], ylabels=[t.get_text() for t in ax.get_yticklabels()])
        for img in ax.images:
            a = np.asarray(img.get_array())
            if a.ndim==2:
                panel["matrix"] = dict(values=[[_num(v) for v in row] for row in a], xlabels=[t.get_text() for t in ax.get_xticklabels()], ylabels=[t.get_text() for t in ax.get_yticklabels()])
        if series or panel.get("matrix"):
            panels.append(panel)
    if panels:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"panels": panels}, allow_nan=False), encoding="utf-8")
