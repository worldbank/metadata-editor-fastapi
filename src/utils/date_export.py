"""Write date variables as dates in every export format.

The editor stores a variable's data as CSV, where dates are ISO text ("2020-01-31",
"2020-01-31 13:30:05", "13:30:05") or, for Stata formats pyreadstat does not convert
(%tm, %tq, %tw, %th, %ty, %tb) and for files read through the pandas fallback, the raw
Stata counts. For each date variable the editor sends its category (date, datetime,
time), its unit (precision), the format to write for each application (target_formats,
resolved by the editor from the variable's date pattern: application/libraries/
Date_formats.php), its display format (name), the format the data file had (source_name)
and its storage type there (readstat_type, kept for Stata). Older editors send no unit or
target_formats; the unit then comes from name / source_name.

Export works from an application-neutral description of the variable, a DateSpec
(category + unit: day, second, time, month, quarter, halfyear, week, year), and
writes it the way the target stores dates:

- Stata: numbers since 1960 (days, ms, months, ...) with a %t format
- SPSS:  seconds since 1582-10-14 (or since midnight for times) with DATE, DATETIME, TIME,
         MOYR, QYR or WKYR
- SAS:   days or seconds since 1960 with DATE9, DATETIME20, TIME8, MONYY7, YYQ6, YEAR4
- CSV / JSON: ISO 8601 text (2020-01-31, 2020-01, 2020-Q1, 2020; weeks and half-years
              keep the date)

The format written is target_formats[application] when its unit matches; otherwise the
display format when it belongs to the target application and has the same unit; otherwise
the target's standard format for the unit.
Stata extended missings (.a-.z) stay letters for Stata and CSV and become system missing
elsewhere (as for other numeric variables).
"""

from __future__ import annotations

import datetime as _dt
import logging
import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

from src.utils.date_formats import date_category

logger = logging.getLogger(__name__)

STATA_EPOCH = pd.Timestamp("1960-01-01")
# Timestamps are kept in millisecond resolution: pandas' default (nanoseconds) only holds
# 1677-09-21 to 2262-04-11, milliseconds hold any year 1-9999 and keep Stata %tc detail.
_TS = "datetime64[ms]"
_EPOCH_MS = np.datetime64("1960-01-01T00:00:00", "ms")
# SPSS counts seconds from 1582-10-14, before what pandas timestamps (ns) can hold, so
# SPSS values are computed from the Stata epoch plus this fixed offset.
SPSS_TO_STATA_SECONDS = 11_903_760_000

_STATA_UNIT = {
    "d": "day", "c": "second", "C": "second", "m": "month", "q": "quarter",
    "h": "halfyear", "w": "week", "y": "year", "b": "bday",
}
_SPSS_UNIT = {
    "DATE": "day", "ADATE": "day", "EDATE": "day", "SDATE": "day", "JDATE": "day",
    "MOYR": "month", "QYR": "quarter", "WKYR": "week",
    "DATETIME": "second", "YMDHMS": "second",
    "TIME": "time", "DTIME": "time", "MTIME": "time",
}
_CATEGORY_UNIT = {"date": "day", "datetime": "second", "time": "time"}
_ALL_UNITS = {"day", "second", "time", "month", "quarter", "halfyear", "week", "year"}

_SPSS_STANDARD = {
    "day": "DATE11", "second": "DATETIME20", "time": "TIME8",
    "month": "MOYR8", "quarter": "QYR6", "week": "WKYR8", "halfyear": "DATE11",
}
_STATA_STANDARD = {
    "day": "%td", "second": "%tc", "time": "%tcHH:MM:SS", "month": "%tm",
    "quarter": "%tq", "halfyear": "%th", "week": "%tw", "year": "%ty",
}
_SAS_STANDARD = {
    "day": "DATE9", "second": "DATETIME20", "time": "TIME8", "month": "MONYY7",
    "quarter": "YYQ6", "halfyear": "DATE9", "week": "DATE9", "year": "YEAR4",
}

_LETTER = re.compile(r"^[a-z]$")
# Stata integer storage; the top values are kept for missing codes.
_INT_TYPES = {"int8": "Int8", "int16": "Int16", "int32": "Int32"}
_INT_LIMIT = {"Int8": 100, "Int16": 32_740, "Int32": 2_147_483_620}


@dataclass(frozen=True)
class DateSpec:
    """What a date variable holds, independent of any application."""

    category: str  # date | datetime | time
    unit: str  # day | second | time | month | quarter | halfyear | week | year | bday


def format_unit(fmt: object) -> tuple[str, str] | None:
    """(application, unit) for a Stata or SPSS date format, else None."""
    if not isinstance(fmt, str) or date_category(fmt) is None:
        return None
    fmt = fmt.strip()
    m = re.match(r"^%-?t([cCdwmqhyb])", fmt)
    if m:
        if date_category(fmt) == "time":
            return "stata", "time"
        return "stata", _STATA_UNIT[m.group(1)]
    m = re.match(r"^([A-Z]+)", fmt.upper())
    if m and m.group(1) in _SPSS_UNIT:
        return "spss", _SPSS_UNIT[m.group(1)]
    return None


def spec_for(info: dict) -> DateSpec | None:
    """DateSpec from the editor's {category, name, source_name}; None if not a date."""
    category = info.get("category")
    if category not in _CATEGORY_UNIT:
        return None
    unit = info.get("unit")
    if isinstance(unit, str) and unit in _ALL_UNITS and _compatible(category, unit):
        return DateSpec(category, unit)
    for key in ("name", "source_name"):
        parsed = format_unit(info.get(key))
        if parsed and _compatible(category, parsed[1]):
            return DateSpec(category, parsed[1])
    return DateSpec(category, _CATEGORY_UNIT[category])


def _compatible(category: str, unit: str) -> bool:
    if category == "time":
        return unit == "time"
    if category == "datetime":
        return unit == "second"
    return unit not in ("second", "time")


# ---------------------------------------------------------------------------
# Reading the stored values into neutral form
# ---------------------------------------------------------------------------

def _ts_series(values, index) -> pd.Series:
    """Series of ms-resolution timestamps from datetimes / NaT (any year 1-9999)."""
    arr = np.array([np.datetime64("NaT", "ms") if v is None or v is pd.NaT else np.datetime64(v, "ms") for v in values],
                   dtype="datetime64[ms]")
    return pd.Series(arr, index=index, dtype=_TS)


def _ms_after_epoch(ms: pd.Series) -> pd.Series:
    """Timestamps (ms resolution) for milliseconds since 1960-01-01; NaN stays NaT."""
    out = pd.Series(pd.NaT, index=ms.index, dtype=_TS)
    ok = ms.notna()
    if ok.any():
        offsets = np.round(ms[ok].to_numpy(dtype="float64")).astype("int64").astype("timedelta64[ms]")
        out[ok] = _EPOCH_MS + offsets
    return out


def _stata_counts_to_timestamps(values: pd.Series, unit: str) -> pd.Series:
    n = pd.to_numeric(values, errors="coerce")
    out = pd.Series(pd.NaT, index=values.index, dtype=_TS)
    ok = n.notna()
    if not ok.any():
        return out
    v = n[ok]
    if unit == "day":
        return _ms_after_epoch(n * 86_400_000)
    if unit in ("second", "time"):
        return _ms_after_epoch(n)
    if unit in ("month", "quarter", "halfyear"):
        months = v * {"month": 1, "quarter": 3, "halfyear": 6}[unit]
        dates = [_month_start(1960 * 12 + int(x)) for x in months]
    elif unit == "year":
        dates = [_dt.datetime(int(x), 1, 1) for x in v]
    elif unit == "week":
        # Stata: 52 weeks a year, week 52 absorbing the last 1-2 days.
        dates = [
            _dt.datetime(1960 + int(x) // 52, 1, 1) + _dt.timedelta(days=7 * (int(x) % 52))
            for x in v
        ]
    else:
        return out
    full = [None] * len(n)
    for pos, d in zip(np.flatnonzero(ok.to_numpy()), dates):
        full[pos] = d
    return _ts_series(full, values.index)


def _month_start(month_index: int) -> _dt.datetime:
    """First day of a month counted as year * 12 + (month - 1)."""
    return _dt.datetime(month_index // 12, month_index % 12 + 1, 1)


def _spss_seconds_to_timestamps(values: pd.Series) -> pd.Series:
    n = pd.to_numeric(values, errors="coerce")
    return _ms_after_epoch((n - SPSS_TO_STATA_SECONDS) * 1000)


def _parse_iso(text: pd.Series, present: pd.Series) -> pd.Series:
    """ISO 8601 text as timestamps (ms resolution); unreadable values are NaT.

    pandas' parser is fast but stops at 1677-2262; values it cannot read are tried again
    with Python's parser, which reads any year 1-9999.
    """
    ts = pd.to_datetime(text.astype("string"), format="ISO8601", errors="coerce")
    ts = ts.astype(_TS) if ts.dt.tz is None else ts.dt.tz_localize(None).astype(_TS)
    retry = present & ts.isna()
    if retry.any():
        arr = ts.to_numpy(dtype="datetime64[ms]").copy()
        positions = {idx: pos for pos, idx in enumerate(ts.index)}
        for idx, value in text[retry].items():
            value = str(value).strip()
            if re.fullmatch(r"\d{4}-\d{2}", value):  # year-month: the first of the month
                value += "-01"
            try:
                parsed = _dt.datetime.fromisoformat(value.replace(" ", "T", 1))
            except ValueError:
                continue
            if parsed.tzinfo is not None:
                parsed = parsed.replace(tzinfo=None)
            arr[positions[idx]] = np.datetime64(parsed, "ms")
        ts = pd.Series(arr, index=ts.index, dtype=_TS)
    return ts


@dataclass
class _Neutral:
    """Values as timestamps (date/datetime) or seconds since midnight (time)."""

    values: pd.Series
    letters: pd.Series  # Stata extended-missing letters, else NaN


def _read_neutral(series: pd.Series, spec: DateSpec, info: dict) -> tuple[_Neutral | None, str | None]:
    """Neutral values for one column, or (None, reason) when they cannot be read safely."""
    raw = series.astype(object)
    as_text = raw.where(raw.isna(), raw.astype(str).str.strip())
    letters = as_text.where(as_text.astype(str).str.match(_LETTER) & as_text.notna())
    rest = raw.where(letters.isna())
    present = rest.notna() & (as_text.astype(str) != "")

    numeric = pd.to_numeric(rest, errors="coerce")
    all_numeric = bool(present.any()) and bool(numeric[present].notna().all())

    if all_numeric:
        source = format_unit(info.get("source_name")) or format_unit(info.get("name"))
        if source is None and spec.unit == "year":
            # Plain year numbers (e.g. a CSV column marked YYYY) are the years themselves
            v = numeric[present]
            if bool(((v % 1 == 0) & (v >= 1) & (v <= 9999)).all()):
                source = ("stata", "year")
        if source is None:
            return None, "numbers with no date format to read them by"
        app, unit = source
        if app == "stata":
            ts = _stata_counts_to_timestamps(numeric, unit)
        else:
            if unit == "time":
                return _Neutral(numeric.astype("float64"), letters), None
            ts = _spss_seconds_to_timestamps(numeric)
        if spec.category == "time":
            secs = (ts - ts.dt.normalize()).dt.total_seconds()
            return _Neutral(secs, letters), None
        return _Neutral(ts, letters), None

    text = rest.where(present)
    if spec.category == "time":
        td = pd.to_timedelta(text.astype("string"), errors="coerce")
        secs = td.dt.total_seconds().copy()
        # A Stata clock (%tcHH:MM:SS) is stored as a full date-time: keep the time of day.
        retry = present & secs.isna()
        if retry.any():
            ts = _parse_iso(text[retry], present[retry])
            secs[retry] = (ts - ts.dt.normalize()).dt.total_seconds()
        if secs[present].isna().any():
            return None, _unreadable(text, secs, present)
        return _Neutral(secs, letters), None

    ts = _parse_iso(text, present)
    if ts[present].isna().any():
        return None, _unreadable(text, ts, present)
    return _Neutral(ts, letters), None


def _unreadable(text: pd.Series, parsed: pd.Series, present: pd.Series) -> str:
    bad = text[present & parsed.isna()]
    return f"{len(bad)} value(s) are not ISO 8601 dates (e.g. {bad.iloc[0]!r})"


# ---------------------------------------------------------------------------
# Writing for the target
# ---------------------------------------------------------------------------

def _keep_or_standard(info: dict, app: str, unit: str, standard: dict) -> str:
    targets = info.get("target_formats")
    if isinstance(targets, dict) and info.get("unit") == unit:
        chosen = targets.get(app)
        if isinstance(chosen, str) and chosen.strip():
            chosen = chosen.strip()
            if app == "stata" and re.match(r"^%-?tC", chosen):
                return chosen.replace("tC", "tc", 1)
            return chosen
    name = info.get("name")
    parsed = format_unit(name)
    if parsed == (app, unit):
        name = name.strip()
        # %tC counts leap seconds; values here do not, so write the plain clock.
        if app == "stata" and re.match(r"^%-?tC", name):
            return name.replace("tC", "tc", 1)
        return name
    return standard[unit]


def _encode_stata(n: _Neutral, spec: DateSpec, info: dict):
    unit = spec.unit
    if unit == "bday":
        return None, None, "Stata business calendars cannot be converted; values left as they are"
    v = n.values
    if spec.category == "time":
        out = v * 1000.0
    else:
        ts = v
        if unit == "day":
            out = (ts - STATA_EPOCH).dt.days.astype("float64").copy()
            out[ts.isna()] = np.nan
        elif unit == "second":
            out = (ts - STATA_EPOCH).dt.total_seconds() * 1000.0
        elif unit in ("month", "quarter", "halfyear"):
            months = (ts.dt.year - 1960) * 12 + (ts.dt.month - 1)
            out = (months // {"month": 1, "quarter": 3, "halfyear": 6}[unit]).astype("float64")
        elif unit == "year":
            out = ts.dt.year.astype("float64")
        elif unit == "week":
            out = ((ts.dt.year - 1960) * 52 + np.minimum((ts.dt.dayofyear - 1) // 7, 51)).astype("float64")
        else:
            return None, None, f"unit {unit} not supported"
    fmt = _keep_or_standard(info, "stata", unit, _STATA_STANDARD)
    out = pd.to_numeric(out, errors="coerce").astype("float64")
    has_letter = n.letters.notna()
    if not has_letter.any():
        # Keep the storage type the data file had (readstat_type): an int32 %tm stays
        # int32, a double %td stays double. Without it, double (holds every unit).
        int_type = _INT_TYPES.get(info.get("readstat_type"))
        present = out.dropna()
        if int_type and (present % 1 == 0).all() and (
            present.empty or present.abs().max() <= _INT_LIMIT[int_type]
        ):
            return out.astype(int_type), fmt, None
        return out, fmt, None
    # Extended missings stay letters; write_dta stores them as .a-.z (missing_user_values).
    col = out.astype(object)
    col[has_letter] = n.letters[has_letter]
    return col, fmt, None


def _encode_spss(n: _Neutral, spec: DateSpec, info: dict):
    unit = spec.unit
    warning = None
    if spec.category == "time":
        out = n.values.astype("float64")
    elif unit == "year":
        out = n.values.dt.year.astype("float64")
        return out, "F4.0", "SPSS has no year-only date format; written as the year number"
    else:
        if unit == "bday":
            return None, None, "Stata business calendars cannot be converted; values left as they are"
        out = (n.values - STATA_EPOCH).dt.total_seconds() + SPSS_TO_STATA_SECONDS
        if unit == "halfyear":
            warning = "SPSS has no half-year format; the dates are kept and shown as full dates"
    fmt = _keep_or_standard(info, "spss", unit, _SPSS_STANDARD)
    return out, fmt, warning


def _encode_sas(n: _Neutral, spec: DateSpec, info: dict):
    unit = spec.unit
    if unit == "bday":
        return None, None, "Stata business calendars cannot be converted; values left as they are"
    if spec.category == "time":
        return n.values.astype("float64"), _keep_or_standard(info, "sas", "time", _SAS_STANDARD), None
    ts = n.values
    if unit == "second":
        out = (ts - STATA_EPOCH).dt.total_seconds()
    else:
        out = (ts - STATA_EPOCH).dt.days.astype("float64").copy()
        out[ts.isna()] = np.nan
    return out, _keep_or_standard(info, "sas", unit, _SAS_STANDARD), None


def _encode_text(n: _Neutral, spec: DateSpec):
    unit = spec.unit
    v = n.values
    if spec.category == "time":
        secs = v
        ok = secs.notna()
        out = pd.Series(np.nan, index=v.index, dtype=object)
        s = secs[ok]
        whole = s.round().astype("int64")
        frac = (s - s.round()).abs() > 1e-9
        text = [
            f"{x // 3600:02d}:{x % 3600 // 60:02d}:{x % 60:02d}" if not f else
            f"{int(y) // 3600:02d}:{int(y) % 3600 // 60:02d}:{y % 60:06.3f}"
            for x, y, f in zip(whole, s, frac)
        ]
        out[ok] = text
    else:
        ts = v
        ok = ts.notna()
        out = pd.Series(np.nan, index=v.index, dtype=object)
        t = ts[ok]
        if unit == "second":
            has_ms = bool((t.dt.microsecond != 0).any())
            out[ok] = t.dt.strftime("%Y-%m-%d %H:%M:%S.%f").str[:-3] if has_ms else t.dt.strftime("%Y-%m-%d %H:%M:%S")
        elif unit == "month":
            out[ok] = t.dt.strftime("%Y-%m")
        elif unit == "quarter":
            out[ok] = t.dt.year.astype(str) + "-Q" + t.dt.quarter.astype(str)
        elif unit == "year":
            out[ok] = t.dt.year.astype(str)
        elif unit == "bday":
            return None
        else:  # day, week, halfyear: the date itself (no ISO text form for weeks or half-years here)
            out[ok] = t.dt.strftime("%Y-%m-%d")
    return out.where(n.letters.isna(), n.letters)


def apply_date_formats(df: pd.DataFrame, date_formats: dict | None, export_format: str):
    """Convert date columns in place for export_format.

    Returns (variable_format for pyreadstat, converted column names, warnings).
    A column whose values cannot be read safely is left as it is, with a warning.
    """
    variable_format: dict[str, str] = {}
    converted: set[str] = set()
    warnings_out: list[str] = []
    target = {"stata": "dta", "dta": "dta", "spss": "sav", "sav": "sav",
              "sas": "xpt", "xpt": "xpt", "csv": "text", "json": "text"}.get(export_format)
    if not target or not date_formats:
        return variable_format, converted, warnings_out

    for col, info in date_formats.items():
        if col not in df.columns or not isinstance(info, dict):
            continue
        spec = spec_for(info)
        if spec is None:
            continue
        neutral, reason = _read_neutral(df[col], spec, info)
        if neutral is None:
            warnings_out.append(f"{col}: not written as a date ({reason}); values left as they are.")
            continue
        if target == "text":
            out = _encode_text(neutral, spec)
            if out is None:
                warnings_out.append(f"{col}: Stata business calendars cannot be converted; values left as they are.")
                continue
            df[col] = out
            converted.add(col)
            continue
        encoder = {"dta": _encode_stata, "sav": _encode_spss, "xpt": _encode_sas}[target]
        out, fmt, warning = encoder(neutral, spec, info)
        if warning:
            warnings_out.append(f"{col}: {warning}.")
        if out is None:
            continue
        if target != "dta":
            out = pd.to_numeric(out, errors="coerce").astype("float64")
        df[col] = out
        variable_format[col] = fmt
        converted.add(col)

    for w in warnings_out:
        logger.warning("Date export: %s", w)
    return variable_format, converted, warnings_out
