"""Formatted Excel workbooks for the detailed results (openpyxl).

A workbook is written with `write_workbook(path, readme, sheets)`:
    readme   list of (field, text) rows shown on a first sheet named "README"
    sheets   list of Sheet objects, one per worksheet

Formatting: a coloured header row, frozen header and first columns, filters, banded rows (or
one band per instance), number formats per column, and colour scales on the gap columns (green
for the lowest values, red for the highest).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

from openpyxl import Workbook
from openpyxl.formatting.rule import ColorScaleRule, DataBarRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

HEAD_FILL = PatternFill("solid", fgColor="1F4E79")   # dark blue
HEAD_FONT = Font(bold=True, color="FFFFFF")
TITLE_FONT = Font(bold=True, size=13, color="1F4E79")
BAND_FILL = PatternFill("solid", fgColor="EEF3FA")   # light blue band
KEY_FILL = PatternFill("solid", fgColor="FFF4D6")    # light amber, for highlighted rows
THIN = Side(style="thin", color="C9D3E0")
BORDER = Border(bottom=THIN)


@dataclass
class Sheet:
    name: str
    columns: list                 # list of (header, number_format or None, width or None)
    rows: list                    # list of lists, one per row
    band_key: int | None = None   # column index: rows with the same value share a band
    gap_columns: list = field(default_factory=list)    # headers that get a green-red colour scale
    bar_columns: list = field(default_factory=list)    # headers that get data bars
    highlight: callable = None    # function(row) -> True to fill the row in amber
    freeze_cols: int = 1
    note: str | None = None       # one line written above the table


def _fmt_width(header, values):
    longest = max([len(str(header))] + [len(f"{v:.4f}") if isinstance(v, float) else len(str(v)) for v in values[:400]])
    return min(60, max(8, longest + 2))


def write_sheet(ws, sh: Sheet):
    r0 = 1
    if sh.note:
        ws.cell(row=1, column=1, value=sh.note).font = Font(italic=True, color="595959")
        r0 = 3
    for j, (h, fmt, width) in enumerate(sh.columns, 1):
        c = ws.cell(row=r0, column=j, value=h)
        c.fill, c.font = HEAD_FILL, HEAD_FONT
        c.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        col_vals = [row[j - 1] for row in sh.rows]
        ws.column_dimensions[get_column_letter(j)].width = width or _fmt_width(h, col_vals)
    ws.row_dimensions[r0].height = 32
    band, last, on = None, object(), False
    for i, row in enumerate(sh.rows, r0 + 1):
        if sh.band_key is not None:
            if row[sh.band_key] != last:
                on, last = not on, row[sh.band_key]
            band = on
        else:
            band = (i - r0) % 2 == 0
        hl = sh.highlight(row) if sh.highlight else False
        for j, v in enumerate(row, 1):
            if isinstance(v, float) and v != v:   # NaN -> empty cell
                v = None
            c = ws.cell(row=i, column=j, value=v)
            fmt = sh.columns[j - 1][1]
            if fmt:
                c.number_format = fmt
            c.border = BORDER
            if hl:
                c.fill = KEY_FILL
            elif band:
                c.fill = BAND_FILL
    last_row = r0 + len(sh.rows)
    ws.freeze_panes = ws.cell(row=r0 + 1, column=sh.freeze_cols + 1)
    if sh.rows:
        ws.auto_filter.ref = f"A{r0}:{get_column_letter(len(sh.columns))}{last_row}"
        heads = [c[0] for c in sh.columns]
        for h in sh.gap_columns:
            if h in heads:
                L = get_column_letter(heads.index(h) + 1)
                ws.conditional_formatting.add(f"{L}{r0 + 1}:{L}{last_row}", ColorScaleRule(
                    start_type="min", start_color="63BE7B", mid_type="percentile", mid_value=50,
                    mid_color="FFEB84", end_type="max", end_color="F8696B"))
        for h in sh.bar_columns:
            if h in heads:
                L = get_column_letter(heads.index(h) + 1)
                ws.conditional_formatting.add(f"{L}{r0 + 1}:{L}{last_row}",
                                              DataBarRule(start_type="min", end_type="max", color="5B9BD5"))


def write_workbook(path, title, readme, sheets):
    """README sheet (title and (field, text) rows) followed by the data sheets."""
    wb = Workbook()
    ws = wb.active
    ws.title = "README"
    ws.cell(row=1, column=1, value=title).font = TITLE_FONT
    for k, (a, b) in enumerate(readme, 3):
        ws.cell(row=k, column=1, value=a).font = Font(bold=True, color="1F4E79")
        c = ws.cell(row=k, column=2, value=b)
        c.alignment = Alignment(wrap_text=True, vertical="top")
        ws.cell(row=k, column=1).alignment = Alignment(vertical="top")
    ws.column_dimensions["A"].width = 26
    ws.column_dimensions["B"].width = 110
    for sh in sheets:
        write_sheet(wb.create_sheet(sh.name[:31]), sh)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    wb.save(path)
    return path


# number formats
INT = "0"
COST = "0.00"
GAP = "0.00"
TIME = "0.0"
P = "0.0000"
