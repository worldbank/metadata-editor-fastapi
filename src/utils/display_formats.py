"""Numeric display formats for Stata and SPSS exports.

The editor sends each numeric variable's display format (``%04.0f``, ``%9.2fc``, ``N4``,
``F8.2``, ...): the one read from the data file, or the one the user typed. A display
format only changes how values are shown (zero padding, decimals, thousands separators),
never the values.

``target_display_format(fmt, target)`` gives the format to write for ``target``
("dta" or "sav"): the same format when it already belongs to that program, a translation
when there is a clear match, else None (the writer's default, as before).

    Stata            SPSS
    %0w.0f    <->    Nw          zero padded, e.g. 0100
    %w.df     <->    Fw.d
    %w.dfc    <->    COMMAw.d    thousands separators
    %w.de     <->    Ew.d
    %w.dg     ->     (none)      Stata's general format has no SPSS match
    DOLLARw.d, PCTw.d, DOTw.d -> %w.df (the symbol is lost)

Date formats are not handled here: src/utils/date_export.py writes those.
"""

import re
from typing import Dict, Iterable, List, Optional, Tuple

# Stata numeric: %[-][0]w.d{f|g|e}[c]  (left-align and comma flags allowed)
_STATA = re.compile(r"^%(-)?(0)?(\d+)\.(\d+)([fge])(c)?$", re.IGNORECASE)
# SPSS numeric: TYPEw[.d]
_SPSS = re.compile(r"^(F|N|COMMA|DOT|DOLLAR|PCT|E)(\d+)(?:\.(\d+))?$", re.IGNORECASE)

_SPSS_MAX_WIDTH = 40
_SPSS_MAX_DECIMALS = 16
_STATA_MAX_WIDTH = 244


def _parse(fmt: str) -> Optional[dict]:
    """Neutral form: {program, kind, width, decimals, left, zero, comma}, or None."""
    fmt = (fmt or "").strip()
    m = _STATA.match(fmt)
    if m:
        left, zero, w, d, kind, comma = m.groups()
        return {"program": "dta", "kind": kind.lower(), "width": int(w), "decimals": int(d),
                "left": bool(left), "zero": bool(zero), "comma": bool(comma)}
    m = _SPSS.match(fmt)
    if m:
        kind, w, d = m.groups()
        return {"program": "sav", "kind": kind.upper(), "width": int(w),
                "decimals": int(d) if d is not None else 0}
    return None


def _valid_stata(p: dict) -> bool:
    return 1 <= p["width"] <= _STATA_MAX_WIDTH and p["decimals"] < p["width"]


def _valid_spss(kind: str, w: int, d: int) -> bool:
    if not (1 <= w <= _SPSS_MAX_WIDTH) or d > _SPSS_MAX_DECIMALS:
        return False
    if kind == "N":
        return d == 0
    return d < w


def _spss_text(kind: str, w: int, d: int) -> str:
    return f"{kind}{w}" if kind == "N" else f"{kind}{w}.{d}"


def target_display_format(fmt: str, target: str) -> Optional[str]:
    """Format to write for target ("dta"/"stata" or "sav"/"spss"), or None for the default."""
    target = {"stata": "dta", "spss": "sav"}.get(target, target)
    p = _parse(fmt)
    if p is None or target not in ("dta", "sav"):
        return None
    w, d = p["width"], p["decimals"]

    if p["program"] == "dta":
        if not _valid_stata(p):
            return None
        if target == "dta":
            return fmt.strip()
        kind = p["kind"]
        if kind == "f" and p["zero"] and d == 0 and not p["comma"]:
            return _spss_text("N", w, 0) if _valid_spss("N", w, 0) else None
        if kind == "f":
            spss_kind = "COMMA" if p["comma"] else "F"
        elif kind == "e":
            spss_kind = "E"
        else:  # g: no SPSS match
            return None
        return _spss_text(spss_kind, w, d) if _valid_spss(spss_kind, w, d) else None

    # SPSS source
    kind = p["kind"]
    if not _valid_spss(kind, w, d):
        return None
    if target == "sav":
        return _spss_text(kind, w, d)
    if kind == "N":
        return f"%0{w}.0f"
    if kind == "E":
        out = f"%{w}.{d}e"
    elif kind == "COMMA":
        out = f"%{w}.{d}fc"
    else:  # F, DOT, DOLLAR, PCT
        out = f"%{w}.{d}f"
    return out if d < w <= _STATA_MAX_WIDTH else None


def display_formats_for_export(
    display_formats: Dict[str, str], target: str, columns: Iterable[str], skip: Iterable[str] = ()
) -> Tuple[Dict[str, str], List[str]]:
    """{column: format} to pass to pyreadstat for target, plus warnings for formats left out.

    Only columns in ``columns`` and not in ``skip`` (dates, text) are used.
    """
    cols = set(columns)
    skip = set(skip)
    out: Dict[str, str] = {}
    warnings: List[str] = []
    label = {"dta": "Stata", "stata": "Stata", "sav": "SPSS", "spss": "SPSS"}.get(target, target)
    for name, fmt in (display_formats or {}).items():
        if name not in cols or name in skip or not fmt:
            continue
        written = target_display_format(fmt, target)
        if written:
            out[name] = written
            continue
        # Warn only for a format that means something here: Stata's general %w.dg
        # (the usual default) and formats of other kinds (text, dates) just get the
        # writer's default, as before.
        p = _parse(fmt)
        if p is not None and not (p["program"] == "dta" and p["kind"] == "g"):
            warnings.append(f"{name}: display format {fmt} has no {label} equivalent; the default format was used")
    return out, warnings
