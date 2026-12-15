"""Builds reports/milestone1_progress_report.md from the template by inserting the result tables and figures that the
pipeline wrote to outputs/. Numbers in tables therefore always match the code's output.

The organized view (outputs/figures/<group>/, outputs/tables/<group>/) is refreshed first, and figure links point at it.
A table or figure that this copy of the project has not produced is reported in the text instead of stopping the build.
"""
import re

import pandas as pd

from src.common import ROOT, load_config
from src.output_layout import figure_href, organize, table_path


def _missing(name):
    return f"*`{name}` is not in `outputs/` in this copy of the project, so this line has nothing to show.*"


def _table(name, cols=None):
    path = table_path(name)
    if path is None:
        return _missing(name)
    df = pd.read_csv(path)
    if len(df.columns) and df.columns[0].startswith("Unnamed"):
        df = df.rename(columns={df.columns[0]: ""})
    if cols:
        wanted = [c.strip() for c in cols.split(",")]
        keep = [c for c in wanted if c in df.columns]          # a renamed column must not stop the report
        if keep:
            df = df[keep]
    df = df.fillna("")
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: f"{v:,.3f}" if abs(v) < 1000 and v != int(v) else f"{v:,.0f}" if v == int(v) else f"{v:,.1f}")
    return df.to_markdown(index=False)


def _figure(name, caption):
    href = figure_href(name)
    if href is None:
        return _missing(name)
    return f"![{caption}]({href})\n\n*{caption}*"


def build_report(refresh=True):
    if refresh:
        try:
            organize(quiet=True)
        except Exception as exc:                              # a missing outputs folder must not stop the report
            print(f"  [report] organized view not refreshed ({exc}); figure links fall back to the flat folders")
    tpl = (ROOT / "reports" / "milestone1_report.template.md").read_text(encoding="utf-8")
    tpl = re.sub(r"\{\{table:([a-z0-9_]+)(?:\|([^}]*))?\}\}", lambda m: _table(m.group(1), m.group(2)), tpl)
    tpl = re.sub(r"\{\{fig:([a-z0-9_]+)\|([^}]*)\}\}", lambda m: _figure(m.group(1), m.group(2)), tpl)
    out = ROOT / "reports" / "milestone1_progress_report.md"
    out.write_text(tpl, encoding="utf-8")
    return out
