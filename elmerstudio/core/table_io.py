"""Pure-Python table import/export: CSV, tab-delimited text, and native OpenXML Excel (.xlsx) with zero extra deps."""
from __future__ import annotations

import csv
import math
import os
import re
import zipfile
from xml.sax.saxutils import escape as _xml_escape


def _try_float(text: str):
    s = text.strip()
    if not s:
        return ""
    try:
        v = float(s)
        return v
    except ValueError:
        return s


def _looks_like_header(cells: list[str]) -> bool:
    """True if at least one non-empty cell is not a finite number (a column title)."""
    non_empty = [c.strip() for c in cells if c.strip()]
    if not non_empty:
        return False
    for c in non_empty:
        try:
            float(c)
        except ValueError:
            return True
    return False


def parse_table_file(path: str) -> tuple[list[str], list[list]]:
    """Parse a CSV, TSV, or whitespace-delimited text table file into (columns, rows).

    Skips empty lines and comment lines starting with '#' or '%'. Detects delimiter and optional header row
    automatically; numeric fields are converted to float while text labels are preserved.
    """
    with open(path, encoding="utf-8-sig", errors="replace") as f:
        raw_lines = [ln.rstrip("\r\n") for ln in f]
    lines = [ln for ln in raw_lines if ln.strip() and not ln.lstrip().startswith(("#", "%"))]
    if not lines:
        raise ValueError(f"{os.path.basename(path)}: file contains no data rows")

    # Detect delimiter from the first few data lines
    sample = lines[:10]
    if any("\t" in ln for ln in sample):
        delim = "\t"
    elif any("," in ln for ln in sample):
        delim = ","
    elif any(";" in ln for ln in sample):
        delim = ";"
    else:
        delim = None

    if delim is not None:
        parsed = [row for row in csv.reader(lines, delimiter=delim) if any(c.strip() for c in row)]
    else:
        parsed = [re.split(r"\s+", ln.strip()) for ln in lines if ln.strip()]

    if not parsed:
        raise ValueError(f"{os.path.basename(path)}: no columns found")

    if _looks_like_header(parsed[0]):
        cols = [c.strip() or f"Col {i + 1}" for i, c in enumerate(parsed[0])]
        data_rows = parsed[1:]
    else:
        ncols = max(len(r) for r in parsed)
        cols = [f"Col {i + 1}" for i in range(ncols)]
        data_rows = parsed

    ncols = max(len(cols), max((len(r) for r in data_rows), default=0))
    while len(cols) < ncols:
        cols.append(f"Col {len(cols) + 1}")

    rows: list[list] = []
    for r in data_rows:
        row = [_try_float(c) for c in r]
        if len(row) < ncols:
            row.extend([""] * (ncols - len(row)))
        rows.append(row[:ncols])
    return cols, rows


def format_cell(val, *, full_precision: bool = False, scientific: bool = False) -> str:
    """Format a table cell value for display or text export."""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if math.isnan(val):
            return "NaN"
        if math.isinf(val):
            return "Inf" if val > 0 else "-Inf"
        if scientific:
            return f"{val:.16e}" if full_precision else f"{val:.6e}"
        return f"{val:.17g}" if full_precision else f"{val:.6g}"
    return str(val)


def write_delimited(path: str, cols: list[str], rows: list[list], *,
                    delimiter: str = ",", full_precision: bool = True, scientific: bool = False):
    """Write a table to CSV (delimiter=',') or tab-delimited text (delimiter='\\t')."""
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter=delimiter)
        w.writerow([str(c) for c in cols])
        for r in rows:
            w.writerow([format_cell(v, full_precision=full_precision, scientific=scientific) for v in r])


def _col_letter(idx: int) -> str:
    """0-based column index -> Excel column letters (0 -> 'A', 25 -> 'Z', 26 -> 'AA')."""
    out = []
    n = idx + 1
    while n > 0:
        n, rem = divmod(n - 1, 26)
        out.append(chr(ord("A") + rem))
    return "".join(reversed(out))


def write_xlsx(path: str, cols: list[str], rows: list[list], sheet_name: str = "Table"):
    """Write a standards-compliant Excel .xlsx workbook using only the Python standard library.

    Numbers are written as native IEEE-754 numeric cells (full precision) and text as inline strings.
    """
    safe_sheet = re.sub(r"[\\/*?:\[\]]", "_", (sheet_name or "Table").strip())[:31] or "Table"

    row_xml: list[str] = []

    def _cell(r_idx: int, c_idx: int, val) -> str:
        ref = f"{_col_letter(c_idx)}{r_idx}"
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val):
            return f'<c r="{ref}"><v>{val:.17g}</v></c>'
        txt = _xml_escape(str(val))
        return f'<c r="{ref}" t="inlineStr"><is><t>{txt}</t></is></c>'

    if cols:
        hdr_cells = "".join(_cell(1, j, str(c)) for j, c in enumerate(cols))
        row_xml.append(f'<row r="1">{hdr_cells}</row>')
        start_row = 2
    else:
        start_row = 1

    for i, r in enumerate(rows):
        r_num = start_row + i
        cells = "".join(_cell(r_num, j, v) for j, v in enumerate(r))
        row_xml.append(f'<row r="{r_num}">{cells}</row>')

    sheet_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        "<sheetData>"
        + "".join(row_xml)
        + "</sheetData></worksheet>"
    )
    content_types = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
        '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
        '<Default Extension="xml" ContentType="application/xml"/>'
        '<Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
        '<Override PartName="/xl/worksheets/sheet1.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>'
        '<Override PartName="/xl/styles.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.styles+xml"/>'
        "</Types>"
    )
    rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/>'
        "</Relationships>"
    )
    workbook_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" '
        'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships">'
        f'<sheets><sheet name="{_xml_escape(safe_sheet)}" sheetId="1" r:id="rId1"/></sheets>'
        "</workbook>"
    )
    wb_rels = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
        '<Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet1.xml"/>'
        '<Relationship Id="rId2" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/styles" Target="styles.xml"/>'
        "</Relationships>"
    )
    styles_xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
        '<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">'
        '<fonts count="1"><font><sz val="11"/><name val="Calibri"/></font></fonts>'
        '<fills count="1"><fill><patternFill patternType="none"/></fill></fills>'
        '<borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>'
        '<cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>'
        '<cellXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/></cellXfs>'
        "</styleSheet>"
    )
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types)
        zf.writestr("_rels/.rels", rels)
        zf.writestr("xl/workbook.xml", workbook_xml)
        zf.writestr("xl/_rels/workbook.xml.rels", wb_rels)
        zf.writestr("xl/styles.xml", styles_xml)
        zf.writestr("xl/worksheets/sheet1.xml", sheet_xml)
