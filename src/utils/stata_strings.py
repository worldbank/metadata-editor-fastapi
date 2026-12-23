"""Fit text columns into what pyreadstat can write to a Stata .dta file.

pyreadstat (readstat) writes fixed-width str# columns only, never strL: at most 244
bytes per value for dta version 12 and older, 2045 bytes for version 13 and later.
A longer value makes write_dta fail for the whole file, so longer text is cut here
(on a UTF-8 character boundary) and reported in the export warnings.
"""

import pandas as pd

STR_MAX_OLD = 244  # dta 115 (Stata 12) and older
STR_MAX = 2045  # dta 117+ (Stata 13 and later)
DEFAULT_VERSION = 12
AUTO_VERSION = 14  # chosen when no version was asked for and the text needs more than 244 bytes


def str_max_for_version(version):
    return STR_MAX_OLD if int(version) < 13 else STR_MAX


def _byte_len(value):
    return len(value.encode("utf-8")) if isinstance(value, str) else 0


def _cut(value, limit):
    if not isinstance(value, str):
        return value
    raw = value.encode("utf-8")
    if len(raw) <= limit:
        return value
    return raw[:limit].decode("utf-8", errors="ignore")


def text_columns(df):
    return [c for c in df.columns if df[c].dtype == object or pd.api.types.is_string_dtype(df[c])]


def fit_stata_strings(df, version=None):
    """Return (df, version, warnings).

    version None means the caller did not choose one: the default (12) is used unless
    some text is longer than 244 bytes, then Stata 14. A version the caller chose is
    kept (they need a file their Stata opens) and longer text is cut to its limit.
    """
    warnings = []
    lengths = {}
    for col in text_columns(df):
        # astype(object): the optimized loader may give categoricals, whose map stays categorical
        longest = df[col].astype(object).map(_byte_len).max()
        if pd.notna(longest) and longest > 0:
            lengths[col] = int(longest)
    longest_all = max(lengths.values()) if lengths else 0

    if version is None:
        version = AUTO_VERSION if longest_all > STR_MAX_OLD else DEFAULT_VERSION
        if version == AUTO_VERSION:
            warnings.append(
                "Saved in Stata 14 format because some text is longer than 244 characters, "
                "which older Stata versions cannot hold."
            )
    version = int(version)
    limit = str_max_for_version(version)

    over = {c: n for c, n in lengths.items() if n > limit}
    if over:
        df = df.copy()
        for col in over:
            values = df[col].astype(object)
            cut = int((values.map(_byte_len) > limit).sum())
            df[col] = values.map(lambda v: _cut(v, limit))
            if limit == STR_MAX_OLD:
                hint = "; choose Stata 13 or later to keep up to 2045"
            else:
                hint = "; Stata long text (strL) cannot be written"
            warnings.append(
                f"{col}: {cut} value(s) longer than {limit} bytes were cut to {limit} bytes "
                f"(longest {over[col]}){hint}."
            )
    return df, version, warnings
