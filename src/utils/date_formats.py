"""Classify Stata and SPSS display formats as date, datetime or time.

The category follows DDI 2.5 <varFormat category="...">, which allows date, time,
currency and other. "datetime" is added so export can tell a date-and-time value
from a plain date without parsing the format again; DDI writers map it to "date".

The editor keeps the same rules in application/libraries/Date_formats.php: change
both together.
"""

from __future__ import annotations

import re

# Stata: %t followed by the unit letter, optionally left-aligned (%-td).
# c/C: milliseconds since 1960 (C counts leap seconds); d: days; w/m/q/h/y: weeks,
# months, quarters, half-years, years; b: business-calendar days.
_STATA_DATE = re.compile(r"^%-?t([cCdwmqhyb])(.*)$")
# A %tc display that shows only the clock, e.g. %tcHH:MM or %tcHH:MM:SS.sss.
_STATA_CLOCK_ONLY = re.compile(r"^[Hh]{1,2}(:MM(:SS(\.s{1,3})?)?)?(\s?(am|pm|AM|PM))?$")

# SPSS format names (the width and decimals that follow are ignored).
# WKDAY and MONTH are left out: they hold a day or month number, not a date.
_SPSS_CATEGORIES = {
    "DATE": "date",
    "ADATE": "date",
    "EDATE": "date",
    "SDATE": "date",
    "JDATE": "date",
    "QYR": "date",
    "MOYR": "date",
    "WKYR": "date",
    "DATETIME": "datetime",
    "YMDHMS": "datetime",
    "TIME": "time",
    "DTIME": "time",
    "MTIME": "time",
}
_SPSS_FORMAT = re.compile(r"^([A-Z]+)\d*(\.\d*)?$")

DATE_CATEGORIES = ("date", "datetime", "time")


def date_category(fmt: object) -> str | None:
    """Return "date", "datetime" or "time" for a Stata or SPSS format, else None."""
    if not isinstance(fmt, str):
        return None
    fmt = fmt.strip()
    if not fmt:
        return None

    stata = _STATA_DATE.match(fmt)
    if stata:
        unit, display = stata.group(1), stata.group(2)
        if unit in "cC":
            return "time" if display and _STATA_CLOCK_ONLY.match(display) else "datetime"
        return "date"
    if fmt.startswith("%"):
        return None

    spss = _SPSS_FORMAT.match(fmt.upper())
    if spss:
        return _SPSS_CATEGORIES.get(spss.group(1))
    return None


def format_schema(meta: object) -> str:
    """DDI varFormat schema for the file the format came from (SPSS or other)."""
    file_format = str(getattr(meta, "file_format", "") or "").lower()
    if file_format.startswith(("sav", "por")):
        return "SPSS"
    return "other"
