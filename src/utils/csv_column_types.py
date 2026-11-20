"""Type CSV columns for the data dictionary without losing what the file says.

The CSV is read as text (only empty cells are missing), then each column is typed here:

- Declared text (dtype object / str / string): kept exactly as written. "NA" is a value.
- Declared numeric intent (passed as ``str`` by DataDictionaryCsv._csv_dtypes_for_read):
  pandas' NA tokens become missing; numeric coercion happens later, after missings.
- Not declared: numeric only when every value that is not an NA token parses as a number
  and none is a zero-padded code ("01", "007"). Then NA tokens are missing, as pandas
  would read them. Otherwise the column stays text with every value kept, so codes such
  as "01" stay apart from 1 (FINDINGS F-12) and a real "NA" code is not lost (F-24).
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

# pandas' default na_values, minus the empty string (empty cells are always missing).
NA_TOKENS = frozenset(
    {
        "#N/A", "#N/A N/A", "#NA", "-1.#IND", "-1.#QNAN", "-NaN", "-nan", "1.#IND",
        "1.#QNAN", "<NA>", "N/A", "NA", "NULL", "NaN", "None", "n/a", "nan", "null",
    }
)

_ZERO_PADDED = re.compile(r"^[+-]?0\d")
_TEXT_SPECS = frozenset({"object", "str", "string", "O"})


def _blank_na_tokens(series: pd.Series) -> pd.Series:
    return series.where(~series.isin(NA_TOKENS), np.nan)


def _is_text_spec(spec) -> bool:
    if spec is object:
        return True
    return isinstance(spec, str) and spec in _TEXT_SPECS


def infer_csv_column(series: pd.Series) -> pd.Series:
    """Type one undeclared column read as text (see module docstring)."""
    non_null = series.dropna()
    values = non_null[~non_null.isin(NA_TOKENS)].astype(str).str.strip()
    if values.empty:
        # Empty or only NA tokens: all missing, as pandas reads it.
        return pd.to_numeric(_blank_na_tokens(series), errors="coerce")
    if values.str.match(_ZERO_PADDED).any():
        return series
    if pd.to_numeric(values, errors="coerce").notna().all():
        blanked = _blank_na_tokens(series)
        return pd.to_numeric(blanked.astype("string").str.strip(), errors="coerce")
    return series


def type_csv_columns(df: pd.DataFrame, dtypes: dict | None) -> pd.DataFrame:
    """Type every column of a CSV read with dtype=str, keep_default_na=False."""
    dtypes = dtypes or {}
    for col in df.columns:
        spec = dtypes.get(col)
        if spec is None:
            df[col] = infer_csv_column(df[col])
        elif spec is str:
            df[col] = _blank_na_tokens(df[col])
        elif _is_text_spec(spec):
            continue
        else:
            blanked = _blank_na_tokens(df[col])
            try:
                df[col] = blanked.astype(spec)
            except (TypeError, ValueError):
                df[col] = blanked
    return df
